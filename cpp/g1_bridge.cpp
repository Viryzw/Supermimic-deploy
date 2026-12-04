// G1 SDK2 DDS bridge, adapted from Deploy/cpp/g1_bridge.cpp.
// The wire order is Unitree's 29-motor PR order. The policy maps joints by name.
// CRC algorithm follows Unitree's BSD-3-Clause G1 low-level example;
// see LICENSES/unitree_sdk2.txt. IPC is local SOCK_SEQPACKET, protocol v3.
#include <unitree/idl/go2/SportModeState_.hpp>
#include <unitree/idl/hg/LowCmd_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <memory>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using unitree_hg::msg::dds_::LowCmd_;
using unitree_hg::msg::dds_::LowState_;
using unitree_go::msg::dds_::SportModeState_;
using namespace unitree::robot;
using Clock = std::chrono::steady_clock;
constexpr int NM = 29;
constexpr double TIMEOUT = 0.1;
constexpr float DAMP_KD = 8.0f;
static volatile sig_atomic_t interrupted = 0;
static void on_signal(int) { interrupted = 1; }
static double now() {
  return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

// Copy each word rather than aliasing an IDL object through uint32_t*.
template<class T> uint32_t crc(const T& msg) {
  static_assert(sizeof(T) % 4 == 0, "SDK message alignment changed");
  uint32_t value = 0xffffffffu;
  const auto* bytes = reinterpret_cast<const unsigned char*>(&msg);
  for (size_t i = 0; i < sizeof(T) / 4 - 1; ++i) {
    uint32_t word;
    std::memcpy(&word, bytes + 4 * i, 4);
    for (uint32_t bit = 0x80000000u; bit; bit >>= 1) {
      const bool high = value & 0x80000000u;
      value <<= 1;
      if (high) value ^= 0x04c11db7u;
      if (word & bit) value ^= 0x04c11db7u;
    }
  }
  return value;
}

#pragma pack(push, 1)
struct State {
  uint32_t tick = 0, mode = 0, buttons = 0, reason = 0;
  uint64_t count = 0, bad_crc = 0;
  double age = 0;
  uint64_t odom_count = 0;
  double odom_age = 0;
  float odom_z = 0;
  float q[NM]{}, dq[NM]{}, quat[4]{}, gyro[3]{};
  float odom_velocity[3]{};
};
struct Command { float q[NM], kp[NM], kd[NM]; };
struct InjectedState {
  uint32_t tick, mode, buttons;
  float q[NM], dq[NM], quat[4], gyro[3];
};
struct InjectedOdom { uint32_t tick; float z, velocity[3]; };
struct EstimatedOdom { uint64_t count; int64_t stamp_ns; float z, velocity[3]; };
struct ObservedCommand {
  uint64_t count = 0;
  uint32_t crc_valid = 0, mode = 0, mode_pr = 0;
  float q[35]{}, kp[35]{}, kd[35]{};
  uint32_t enabled[35]{};
};
#pragma pack(pop)
static_assert(sizeof(State) == 332 && sizeof(Command) == 348,
              "IPC layout changed; update cpp_transport.py");

class Bridge {
 public:
  Bridge(int domain, const std::string& iface, bool peer, bool sync,
         const std::string& odom_topic, bool odom_publisher)
      : peer_(peer), sync_(sync), require_odom_(!odom_topic.empty()),
        odom_publisher_(odom_publisher) {
    ChannelFactory::Instance()->Init(domain, iface);
    if (peer_) {
      states_ = std::make_unique<ChannelPublisher<LowState_>>("rt/lowstate");
      states_->InitChannel();
      commands_ = std::make_unique<ChannelSubscriber<LowCmd_>>("rt/lowcmd");
      commands_->InitChannel([this](const void* p) { on_command(p); }, 1);
      if (require_odom_) {
        odom_states_ = std::make_unique<ChannelPublisher<SportModeState_>>(odom_topic);
        odom_states_->InitChannel();
      }
    } else {
      if (!odom_publisher_) {
        publisher_ = std::make_unique<ChannelPublisher<LowCmd_>>("rt/lowcmd");
        publisher_->InitChannel();
      }
      subscriber_ = std::make_unique<ChannelSubscriber<LowState_>>("rt/lowstate");
      // Native callback runs for every sample: no Python serialization or GIL.
      subscriber_->InitChannel([this](const void* p) { on_state(p); }, 1);
      if (odom_publisher_) {
        odom_states_ = std::make_unique<ChannelPublisher<SportModeState_>>(odom_topic);
        odom_states_->InitChannel();
      } else if (require_odom_) {
        odom_ = std::make_unique<ChannelSubscriber<SportModeState_>>(odom_topic);
        odom_->InitChannel([this](const void* p) { on_odom(p); }, 1);
      }
      if (!sync_ && !odom_publisher_) worker_ = std::thread([this] { writer(); });
    }
  }
  ~Bridge() {
    try { finish(); } catch (...) { /* destructors must not throw */ }
    running_ = false;
    if (worker_.joinable()) worker_.join();
    if (subscriber_) subscriber_->CloseChannel();
    if (odom_) odom_->CloseChannel();
    if (commands_) commands_->CloseChannel();
  }
  State snapshot() {
    std::lock_guard<std::mutex> lock(mu_);
    State out = state_;
    out.age = state_.count ? now() - state_time_ : 1e9;
    out.odom_age = state_.odom_count ? now() - odom_time_ : 1e9;
    out.reason = reason_;
    return out;
  }
  void command(const Command& c) {
    if (odom_publisher_) throw std::runtime_error("odometry publisher cannot send motor commands");
    if (peer_) throw std::runtime_error("peer cannot issue motor commands");
    for (int i = 0; i < NM; ++i) {
      if (!std::isfinite(c.q[i]) || !std::isfinite(c.kp[i]) ||
          !std::isfinite(c.kd[i]) || c.kp[i] < 0 || c.kd[i] < 0)
        throw std::runtime_error("non-finite target or invalid gain");
    }
    std::lock_guard<std::mutex> lock(mu_);
    if (!state_.count) throw std::runtime_error("no valid LowState received");
    if (require_odom_ && (!state_.odom_count || now() - odom_time_ > TIMEOUT)) {
      if (active_) latch(8);
      throw std::runtime_error("no fresh pelvis odometry");
    }
    check_stop();
    if (reason_) throw std::runtime_error("native stop latched: " + std::to_string(reason_));
    command_ = c;
    command_time_ = now();
    active_ = true;
    if (sync_) publish(false);
  }
  void damp() {
    if (peer_ || odom_publisher_) return;
    std::lock_guard<std::mutex> lock(mu_);
    latch(4);
    if (sync_ && active_) publish(true);
  }
  void finish() {
    if (peer_ || finished_) return;
    finished_ = true;
    bool active;
    {
      std::lock_guard<std::mutex> lock(mu_);
      active = active_;
      if (active) latch(4);
    }
    // On EOF/signals the child outlives Python and sends one second of damping.
    if (active && !sync_) std::this_thread::sleep_for(std::chrono::seconds(1));
  }
  void inject(const InjectedState& in, bool corrupt = false) {
    if (!peer_) throw std::runtime_error("state injection requires test peer");
    LowState_ msg{};
    msg.tick(in.tick); msg.mode_machine(static_cast<uint8_t>(in.mode));
    msg.wireless_remote()[2] = in.buttons & 255;
    msg.wireless_remote()[3] = (in.buttons >> 8) & 255;
    for (int i = 0; i < NM; ++i) {
      msg.motor_state()[i].q(in.q[i]); msg.motor_state()[i].dq(in.dq[i]);
    }
    for (int i = 0; i < 4; ++i) msg.imu_state().quaternion()[i] = in.quat[i];
    for (int i = 0; i < 3; ++i) msg.imu_state().gyroscope()[i] = in.gyro[i];
    msg.crc(crc(msg) ^ (corrupt ? 1u : 0u));
    if (!states_->Write(msg)) throw std::runtime_error("LowState publish failed");
  }
  ObservedCommand observed() {
    std::lock_guard<std::mutex> lock(mu_);
    return observed_;
  }
  void inject_odom(const InjectedOdom& in) {
    if (!peer_ || !odom_states_) throw std::runtime_error("odometry injection needs test peer/topic");
    SportModeState_ msg{};
    msg.stamp().sec(static_cast<int32_t>(in.tick / 1000));
    msg.stamp().nanosec((in.tick % 1000) * 1000000u);
    msg.position()[2] = in.z;
    std::copy(in.velocity, in.velocity + 3, msg.velocity().begin());
    if (!odom_states_->Write(msg)) throw std::runtime_error("odometry publish failed");
  }

  void publish_estimate(const EstimatedOdom& in) {
    if (!odom_publisher_) throw std::runtime_error("estimate needs --odom-publisher mode");
    std::lock_guard<std::mutex> lock(mu_);
    if (!state_.count || now() - state_time_ > TIMEOUT || reason_)
      throw std::runtime_error("estimate needs fresh valid LowState without a stop reason");
    if (!in.count || in.count > state_.count || in.count <= published_count_)
      throw std::runtime_error("estimate must reference a new observed LowState sample");
    if (in.stamp_ns <= published_stamp_ || in.stamp_ns / 1000000000 > INT32_MAX ||
        !std::isfinite(in.z) || in.z <= 0 ||
        !std::all_of(in.velocity, in.velocity + 3, [](float v) { return std::isfinite(v); }))
      throw std::runtime_error("invalid estimate or non-increasing measurement timestamp");
    SportModeState_ msg{};
    msg.stamp().sec(static_cast<int32_t>(in.stamp_ns / 1000000000));
    msg.stamp().nanosec(static_cast<uint32_t>(in.stamp_ns % 1000000000));
    msg.position()[2] = in.z;
    std::copy(in.velocity, in.velocity + 3, msg.velocity().begin());
    if (!odom_states_->Write(msg)) throw std::runtime_error("odometry publish failed");
    published_count_ = in.count;
    published_stamp_ = in.stamp_ns;
  }

 private:
  void on_state(const void* p) {
    const auto& msg = *static_cast<const LowState_*>(p);
    std::lock_guard<std::mutex> lock(mu_);
    if (crc(msg) != msg.crc()) { ++state_.bad_crc; return; }
    state_.buttons = uint32_t(msg.wireless_remote()[2]) |
                     (uint32_t(msg.wireless_remote()[3]) << 8);
    // B requests a skill in Python; select remains a native/GIL-independent stop.
    if (state_.buttons & (1u << 3)) latch(1);
    if (msg.mode_pr() != 0) { latch(9); return; }
    if (!valid_sensors(msg)) {
      if (active_) latch(6);
      return;
    }
    if (active_ && state_.mode != msg.mode_machine()) latch(7);
    // A repeated sample must not refresh the state watchdog. tick wraps at 2^32.
    if (state_.count && state_.tick == msg.tick()) return;
    state_.tick = msg.tick(); state_.mode = msg.mode_machine();
    for (int i = 0; i < NM; ++i) {
      state_.q[i] = msg.motor_state()[i].q();
      state_.dq[i] = msg.motor_state()[i].dq();
    }
    for (int i = 0; i < 4; ++i) state_.quat[i] = msg.imu_state().quaternion()[i];
    for (int i = 0; i < 3; ++i) state_.gyro[i] = msg.imu_state().gyroscope()[i];
    state_time_ = now(); ++state_.count;
  }
  static bool valid_sensors(const LowState_& msg) {
    for (int i = 0; i < NM; ++i) {
      const auto& motor = msg.motor_state()[i];
      if (!std::isfinite(motor.q()) || !std::isfinite(motor.dq())) return false;
    }
    for (const float w : msg.imu_state().gyroscope())
      if (!std::isfinite(w)) return false;
    float norm_squared = 0;
    for (const float q : msg.imu_state().quaternion()) norm_squared += q*q;
    return std::isfinite(norm_squared) && std::abs(std::sqrt(norm_squared) - 1.0f) <= 0.05f;
  }
  void on_odom(const void* p) {
    const auto& msg = *static_cast<const SportModeState_*>(p);
    std::lock_guard<std::mutex> lock(mu_);
    // Replayed estimator samples must not keep the odometry watchdog alive.
    const int64_t stamp = int64_t(msg.stamp().sec()) * 1000000000 + msg.stamp().nanosec();
    if (state_.odom_count && stamp <= odom_stamp_) return;
    if (!std::isfinite(msg.position()[2]) ||
        !std::all_of(msg.velocity().begin(), msg.velocity().end(),
                     [](float v) { return std::isfinite(v); })) {
      if (active_) latch(8);
      return;
    }
    state_.odom_z = msg.position()[2];
    std::copy(msg.velocity().begin(), msg.velocity().end(), state_.odom_velocity);
    ++state_.odom_count;
    odom_stamp_ = stamp;
    odom_time_ = now();  // arrival time on the same monotonic clock as LowState
  }
  void on_command(const void* p) {
    const auto& msg = *static_cast<const LowCmd_*>(p);
    std::lock_guard<std::mutex> lock(mu_);
    ++observed_.count;
    observed_.crc_valid = crc(msg) == msg.crc();
    observed_.mode = msg.mode_machine(); observed_.mode_pr = msg.mode_pr();
    for (int i = 0; i < 35; ++i) {
      observed_.q[i] = msg.motor_cmd()[i].q();
      observed_.kp[i] = msg.motor_cmd()[i].kp();
      observed_.kd[i] = msg.motor_cmd()[i].kd();
      observed_.enabled[i] = msg.motor_cmd()[i].mode();
    }
  }
  void latch(uint32_t reason) {
    if (!reason_) {
      reason_ = reason;
      std::cerr << "[C++ SDK] stop latched (" << reason
                << "): 1=select, 2=state timeout, 3=policy timeout, 4=damping, 5=DDS write,"
                   " 6=invalid sensor data, 7=machine mode changed, 8=odometry invalid/stale, 9=not PR\n";
    }
  }
  void check_stop() {
    if (state_.count && now() - state_time_ > TIMEOUT) latch(2);
    if (active_ && !sync_ && now() - command_time_ > TIMEOUT) latch(3);
    if (active_ && require_odom_ && now() - odom_time_ > TIMEOUT) latch(8);
  }
  void publish(bool damping) {
    LowCmd_ msg{};
    msg.mode_pr(0); msg.mode_machine(static_cast<uint8_t>(state_.mode));
    for (int i = 0; i < NM; ++i) {
      auto& m = msg.motor_cmd()[i];
      m.mode(1); m.q(damping ? state_.q[i] : command_.q[i]);
      m.dq(0); m.tau(0); m.kp(damping ? 0 : command_.kp[i]);
      m.kd(damping ? DAMP_KD : command_.kd[i]);
    }
    // Slots 29..34 remain disabled, as in the original deployment controller.
    msg.crc(crc(msg));
    try {
      if (!publisher_->Write(msg)) latch(5);
    } catch (const std::exception&) {
      latch(5);
    }
  }
  void writer() {
    auto deadline = Clock::now();
    while (running_) {
      deadline += std::chrono::milliseconds(2);
      {
        std::lock_guard<std::mutex> lock(mu_);
        check_stop();
        if (active_) publish(reason_ != 0);
      }
      if (Clock::now() > deadline) deadline = Clock::now();
      std::this_thread::sleep_until(deadline);
    }
  }
  bool peer_, sync_, require_odom_, odom_publisher_, active_ = false, finished_ = false;
  uint64_t published_count_ = 0;
  int64_t published_stamp_ = 0;
  std::atomic<bool> running_{true};
  uint32_t reason_ = 0;
  double state_time_ = 0, command_time_ = 0, odom_time_ = 0;
  int64_t odom_stamp_ = -1;
  State state_{};
  Command command_{};
  ObservedCommand observed_{};
  std::mutex mu_;
  std::thread worker_;
  std::unique_ptr<ChannelPublisher<LowCmd_>> publisher_;
  std::unique_ptr<ChannelSubscriber<LowState_>> subscriber_;
  std::unique_ptr<ChannelSubscriber<SportModeState_>> odom_;
  std::unique_ptr<ChannelPublisher<SportModeState_>> odom_states_;
  std::unique_ptr<ChannelPublisher<LowState_>> states_;
  std::unique_ptr<ChannelSubscriber<LowCmd_>> commands_;
};

static void reply(int fd, const void* data = nullptr, size_t size = 0, uint32_t status = 0) {
  std::vector<char> packet(4 + size);
  std::memcpy(packet.data(), &status, 4);
  if (size) std::memcpy(packet.data() + 4, data, size);
  if (send(fd, packet.data(), packet.size(), MSG_NOSIGNAL) != static_cast<ssize_t>(packet.size()))
    throw std::runtime_error("IPC peer disconnected");
}

int main(int argc, char** argv) {
  int domain = -1, fd = -1;
  std::string iface, odom_topic;
  bool peer = false, sync = false, odom_publisher = false;
  try {
    for (int i = 1; i < argc; ++i) {
      std::string arg(argv[i]);
      if (arg == "--test-peer") peer = true;
      else if (arg == "--synchronous") sync = true;
      else if (arg == "--odom-publisher") odom_publisher = true;
      else if (i + 1 < argc && arg == "--fd") fd = std::stoi(argv[++i]);
      else if (i + 1 < argc && arg == "--domain") domain = std::stoi(argv[++i]);
      else if (i + 1 < argc && arg == "--net") iface = argv[++i];
      else if (i + 1 < argc && arg == "--odom-topic") odom_topic = argv[++i];
      else throw std::runtime_error("invalid bridge argument: " + arg);
    }
    if (fd < 0 || domain < 0 || iface.empty())
      throw std::runtime_error("bridge must be started by cpp_transport.py");
    if ((peer || sync) && (domain == 0 || iface != "lo"))
      throw std::runtime_error("test modes require nonzero DDS domain and lo");
    if (odom_publisher && (peer || sync || odom_topic.empty()))
      throw std::runtime_error("odometry publisher requires a topic and cannot use test modes");
    std::signal(SIGINT, on_signal); std::signal(SIGTERM, on_signal);
    std::signal(SIGPIPE, SIG_IGN);
    Bridge bridge(domain, iface, peer, sync, odom_topic, odom_publisher);
    uint32_t version = 3;
    reply(fd, &version, sizeof(version));
    bool done = false;
    while (!done && !interrupted) {
      pollfd poller{fd, POLLIN, 0};
      int ready = poll(&poller, 1, 20);
      if (ready < 0 && errno == EINTR) continue;
      if (ready < 0) break;
      if (!ready) continue;
      std::array<char, 1024> packet{};
      ssize_t size = recv(fd, packet.data(), packet.size(), 0);
      if (size < 4) break;
      uint32_t op;
      std::memcpy(&op, packet.data(), 4);
      try {
        if (op == 1 && size == 4) {
          State s = bridge.snapshot(); reply(fd, &s, sizeof(s));
        } else if (op == 2 && size == 4 + sizeof(Command)) {
          Command c; std::memcpy(&c, packet.data() + 4, sizeof(c));
          bridge.command(c); reply(fd);
        } else if (op == 3 && size == 4) {
          reply(fd); done = true;
        } else if (op == 4 && size == 4) {
          bridge.damp(); reply(fd);
        } else if ((op == 5 || op == 7) && size == 4 + sizeof(InjectedState)) {
          InjectedState s; std::memcpy(&s, packet.data() + 4, sizeof(s));
          bridge.inject(s, op == 7); reply(fd);
        } else if (op == 6 && size == 4) {
          auto c = bridge.observed(); reply(fd, &c, sizeof(c));
        } else if (op == 8 && size == 4 + sizeof(InjectedOdom)) {
          InjectedOdom s; std::memcpy(&s, packet.data() + 4, sizeof(s));
          bridge.inject_odom(s); reply(fd);
        } else if (op == 9 && size == 4 + sizeof(EstimatedOdom)) {
          EstimatedOdom s; std::memcpy(&s, packet.data() + 4, sizeof(s));
          bridge.publish_estimate(s); reply(fd);
        } else throw std::runtime_error("invalid IPC packet");
      } catch (const std::exception& e) {
        const std::string message(e.what());
        reply(fd, message.data(), message.size(), 1);
      }
    }
    bridge.finish();
  } catch (const std::exception& e) {
    std::cerr << "[C++ SDK] " << e.what() << '\n';
    return 1;
  }
  return 0;
}
