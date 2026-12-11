// Original Unitree H1, high-level arm overlay. Joint map and DDS types:
// https://github.com/unitreerobotics/unitree_sdk2/blob/main/example/h1/high_level/h1_arm_sdk_dds_example.cpp
#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <csignal>
#include <iostream>
#include <mutex>
#include <poll.h>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>
#include <system_error>
#include <thread>
#include <unistd.h>

#include <unitree/idl/go2/LowCmd_.hpp>
#include <unitree/idl/go2/LowState_.hpp>
#include <unitree/idl/hg/LowState_.hpp>
#include <unitree/robot/channel/channel_publisher.hpp>
#include <unitree/robot/channel/channel_subscriber.hpp>
#include <unitree/robot/h1/loco/h1_loco_client.hpp>

namespace {
using namespace std::chrono_literals;
using Clock = std::chrono::steady_clock;
using Pose = std::array<double, 9>;
struct Frame { double time; Pose pose; };
using Frames = std::vector<Frame>;
#include "speech_clips.inc"
using Command = unitree_go::msg::dds_::LowCmd_;
using namespace unitree::robot;

constexpr double rad = 3.141592653589793 / 180.0;
// Pose order: waist yaw, right and left shoulder pitch/roll/yaw and elbow.
constexpr std::array<int, 9> motors{6, 12, 13, 14, 15, 16, 17, 18, 19};
constexpr int overlay_weight = 9;
constexpr double waist_speed = 0.5;  // peak radians/sec during interpolation
constexpr double arm_speed = 0.70;
volatile std::sig_atomic_t interrupted = 0;
void interrupt(int) { interrupted = 1; }

Pose pointing_pose(const Pose& initial, double degrees) {
    Pose pose = initial;
    const bool left = degrees > 0;
    const size_t arm = left ? 5 : 1;
    // Share even a small turn between the waist and the pointing arm.
    pose[0] = std::clamp(0.60 * degrees, -60.0, 60.0) * rad;
    const double residual = degrees * rad - pose[0];
    const double side = left ? 1.0 : -1.0;
    const double forward = std::cos(residual);
    const double lateral = std::sin(residual);
    // Open the elbow outwards for frontal targets. Side and rear targets
    // already draw the arm away from the torso.
    const double upper_bearing = residual + side * 22.0 * rad * std::max(0.0, forward);
    constexpr double upper_arm_drop = 34.0 * rad;
    const double mount = side * 25.0 * rad;
    const double upper_x = std::cos(upper_arm_drop) * std::cos(upper_bearing);
    const double upper_y = std::cos(upper_arm_drop) * std::sin(upper_bearing);
    const double upper_z = -std::sin(upper_arm_drop);
    // Undo the mounting tilt, then solve Ry(pitch) Rx(tilt) * (0, 0, -1).
    const double mounted_y = std::cos(mount) * upper_y + std::sin(mount) * upper_z;
    const double mounted_z = -std::sin(mount) * upper_y + std::cos(mount) * upper_z;
    const double tilt = std::asin(std::clamp(mounted_y, -1.0, 1.0));
    const double pitch = std::atan2(-upper_x, -mounted_z);
    // Express the desired horizontal forearm direction in the shoulder frame.
    const double y = std::cos(mount) * lateral;
    const double z = -std::sin(mount) * lateral;
    const double local_x = std::cos(pitch) * forward - std::sin(pitch) * z;
    const double pitched_z = std::sin(pitch) * forward + std::cos(pitch) * z;
    const double local_y = std::cos(tilt) * y + std::sin(tilt) * pitched_z;
    const double local_z = -std::sin(tilt) * y + std::cos(tilt) * pitched_z;
    pose[arm] = pitch;
    pose[arm + 1] = mount + tilt;
    pose[arm + 2] = std::atan2(local_y, local_x);
    pose[arm + 3] = -std::asin(std::clamp(local_z, -1.0, 1.0));
    return pose;
}

constexpr double hold = 0.55;

double move_duration(const Pose& initial, const Pose& target) {
    double duration = 1.0;
    for (size_t i = 0; i < motors.size(); ++i) {
        const double speed = i == 0 ? waist_speed : arm_speed;
        duration = std::max(duration, 1.5 * std::abs(target[i] - initial[i]) / speed);
    }
    return duration;
}

double smooth_step(double progress) {
    double phase = std::clamp(progress, 0.0, 1.0);
    return phase * phase * (3 - 2 * phase);
}

double point_blend(double t, double duration) {
    return smooth_step(std::min(t, 2 * duration + hold - t) / duration);
}

// Offline comparison: move directly between the two pointing poses.
// The gap between segments holds the last frame at the exhibit.
double preview_segment(double start, const Pose& from, const Pose& to) {
    const double duration = move_duration(from, to);
    for (int frame = 0; ; ++frame) {
        const double t = std::min(frame * 0.02, duration);
        const double blend = smooth_step(t / duration);
        std::cout << start + t;
        for (size_t i = 0; i < from.size(); ++i)
            std::cout << ' ' << from[i] + blend * (to[i] - from[i]);
        std::cout << '\n';
        if (t >= duration) return start + duration;
    }
}

double parse_degrees(const std::string& arg) {
    size_t used = 0;
    const double degrees = std::stod(arg, &used);
    if (used != arg.size() || !std::isfinite(degrees) || std::abs(degrees) > 180)
        throw std::invalid_argument("угол вне диапазона [-180, 180]");
    return degrees;
}

struct Feedback {
    std::mutex mutex;
    Pose pose{};
    Clock::time_point updated{};

    template <class State>
    void receive(const State& state) {
        std::lock_guard<std::mutex> lock(mutex);
        for (size_t i = 0; i < motors.size(); ++i)
            pose[i] = state.motor_state().at(motors[i]).q();
        updated = Clock::now();
    }

    bool read(Pose& result) {
        std::lock_guard<std::mutex> lock(mutex);
        if (Clock::now() - updated > 250ms) return false;
        result = pose;
        return std::all_of(result.begin(), result.end(), [](double q) {
            return std::isfinite(q) && std::abs(q) < 6.3;
        });
    }
};

constexpr int no_state = 3;

void wait_for_go(bool interactive) {
    std::cout << "READY" << std::endl;
    if (interactive)
        std::cerr << "Чтобы начать жест, введите GO и нажмите Enter в течение 30 секунд: " << std::flush;
    pollfd input{STDIN_FILENO, POLLIN, 0};
    int status = poll(&input, 1, interactive ? 30000 : 5000);
    if (status == 0) throw std::runtime_error("время ожидания GO истекло, жест отменён");
    if (status < 0) throw std::system_error(errno, std::generic_category(), "ожидание GO");
    std::string start;
    if (!std::getline(std::cin, start)) throw std::runtime_error("ввод закрыт до GO, жест отменён");
    if (start != "GO") throw std::runtime_error("ожидалась строка GO, жест отменён");
}

bool allows_pointing(int fsm) { return fsm == 2 || fsm == 204; }

// One outstanding frame per round trip. Partial lines have the same deadline
// as complete frames, so a stalled SSH connection cannot leave a target active.
bool read_proact_frame(Pose& delta) {
    std::string line;
    const auto deadline = Clock::now() + 350ms;
    for (;;) {
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - Clock::now()).count();
        pollfd input{STDIN_FILENO, POLLIN, 0};
        if (ms <= 0 || interrupted || poll(&input, 1, static_cast<int>(ms)) <= 0)
            throw std::runtime_error("нет свежего кадра ProAct");
        char buf[192];
        const auto count = read(STDIN_FILENO, buf, sizeof(buf));
        if (count <= 0) throw std::runtime_error("соединение ProAct закрыто");
        line.append(buf, static_cast<size_t>(count));
        if (line.size() > sizeof(buf)) throw std::runtime_error("слишком длинный кадр");
        if (line.find('\n') != std::string::npos) break;
    }
    if (line == "IDLE\n") return false;
    if (line.find('\n') != line.size() - 1) throw std::runtime_error("накопились кадры");
    std::istringstream input(line);
    std::string tag;
    if (!(input >> tag) || tag != "ARMS") throw std::runtime_error("неизвестный кадр");
    for (size_t i = 1; i < delta.size(); ++i)
        if (!(input >> delta[i]) || !std::isfinite(delta[i]) || std::abs(delta[i]) > 6.3)
            throw std::runtime_error("некорректный угол руки");
    if (input >> tag) throw std::runtime_error("лишние данные кадра");
    return true;
}

int run_proact(Feedback& feedback, h1::LocoClient& loco) {
    ChannelPublisher<Command> publisher("rt/arm_sdk");
    publisher.InitChannel();
    Command msg{};
    float weight = 0;
    Pose rest{}, command{}, measured{}, delta{};
    // First hardware profile: small excursions from resting arms, outward roll.
    constexpr Pose lower{0, -0.55,-0.36,-0.25,-0.48, -0.55,0,-0.25,-0.48};
    constexpr Pose upper{0, 0.12,0,0.25,0.48, 0.12,0.36,0.25,0.48};
    constexpr Pose joint_min{0,-2.87,-3.11,-4.45,-1.25,-2.87,-0.34,-1.30,-1.25};
    constexpr Pose joint_max{0, 2.87,0.34,1.30,2.61,2.87,3.11,4.45,2.61};
    auto publish = [&] {
        msg.motor_cmd().at(overlay_weight).q(weight);
        return publisher.Write(msg);
    };
    // Mode queries may block. The joint loop must still detect a dead link.
    std::atomic<bool> monitoring{true}, mode_ok{true};
    std::thread monitor([&] {
        while (monitoring.load()) {
            int fsm = -1;
            if (loco.GetFsmId(fsm) != 0 || !allows_pointing(fsm)) {
                mode_ok = false;
                return;
            }
            std::this_thread::sleep_for(200ms);
        }
    });
    try {
        while (!interrupted && mode_ok.load()) {
            const auto tick = Clock::now();
            std::cout << "NEXT" << std::endl;
            const bool moving = read_proact_frame(delta);
            if (!feedback.read(measured) || !mode_ok.load() || interrupted)
                throw std::runtime_error("обратная связь или режим H1 изменились");
            if (moving) {
                if (weight == 0) {
                    command = rest = measured;
                    for (size_t i = 1; i < motors.size(); ++i)
                        if (std::abs(rest[i]) > (i == 4 || i == 8 ? 1.25 : 0.55)
                            || rest[i] < joint_min[i] || rest[i] > joint_max[i])
                            throw std::runtime_error("для ProAct опустите руки H1 в штатную позу");
                }
                for (size_t i = 1; i < motors.size(); ++i) {
                    const double offset = std::clamp(0.45 * delta[i], lower[i], upper[i]);
                    const double target = std::clamp(rest[i] + offset, joint_min[i], joint_max[i]);
                    if (std::abs(command[i] - measured[i]) > 0.35)
                        throw std::runtime_error("рука не следует за командой ProAct");
                    command[i] += std::clamp(target - command[i], -arm_speed * 0.02, arm_speed * 0.02);
                    auto& motor = msg.motor_cmd().at(motors[i]);
                    motor.q(command[i]);
                    motor.kp(60.0f);
                    motor.kd(1.5f);
                }
                weight = std::min(1.0f, weight + 0.05f);
                if (!publish()) throw std::runtime_error("ошибка публикации кадра");
            } else if (weight > 0) {
                weight = std::max(0.0f, weight - 0.05f);
                if (!publish()) throw std::runtime_error("ошибка освобождения рук");
            }
            std::this_thread::sleep_until(tick + 20ms);
        }
    } catch (const std::exception& e) {
        std::cerr << "ProAct H1: " << e.what() << '\n';
    }
    monitoring = false;
    if (weight > 0) {
        weight = 0;
        publish();
    }
    monitor.join();
    return interrupted ? 0 : 1;
}

template <class State>
int run(const char* network, const std::vector<double>& bearings, const Frames* clip, bool probe, bool proact) {
    ChannelFactory::Instance()->Init(0, network);
    Feedback feedback;
    ChannelSubscriber<State> receiver("rt/lowstate");
    receiver.InitChannel([&](const void* data) { feedback.receive(*static_cast<const State*>(data)); }, 1);
    Pose initial{};
    auto deadline = Clock::now() + 3s;
    while (!feedback.read(initial)) {
        if (interrupted) return 1;
        if (Clock::now() >= deadline) return no_state;
        std::this_thread::sleep_for(20ms);
    }
    h1::LocoClient loco;
    loco.SetTimeout(1.0f);
    loco.Init();
    int fsm = -1;
    if (loco.GetFsmId(fsm) != 0) throw std::runtime_error("не удалось прочитать FSM H1");
    if (probe) {
        std::cout << "H1 lowstate OK, FSM=" << fsm << ", waist=" << initial[0]/rad
                  << " deg, pointing_mode=" << (allows_pointing(fsm) ? "allowed" : "blocked") << '\n';
        return 0;
    }
    if (!allows_pointing(fsm))
        throw std::runtime_error("показ недоступен при FSM=" + std::to_string(fsm) + " (допустимы 2 и 204)");
    if (proact) return run_proact(feedback, loco);
    ChannelPublisher<Command> publisher("rt/arm_sdk");
    publisher.InitChannel();
    // Two-phase launch: no joint command until the speech player is ready.
    const bool interactive = isatty(STDIN_FILENO);
    wait_for_go(interactive);
    if (interactive && (loco.GetFsmId(fsm) != 0 || !allows_pointing(fsm)))
        throw std::runtime_error("после GO не подтверждён режим для показа");
    if (!feedback.read(initial)) throw std::runtime_error("устарело состояние H1");
    if (interactive) std::cerr << "GO принято, начинаю показ.\n";
    Frames motion{{0, initial}};
    std::vector<size_t> holds;
    if (clip) {
        // CSV offsets are relative to the measured start. Check the original H1 limits.
        constexpr Pose minimum{-2.35,-2.87,-3.11,-4.45,-1.25,-2.87,-0.34,-1.30,-1.25};
        constexpr Pose maximum{ 2.35, 2.87, 0.34, 1.30, 2.61, 2.87, 3.11, 4.45, 2.61};
        for (const auto& frame : *clip) {
            if (frame.time == 0) continue;
            Pose pose = initial;
            for (size_t i = 0; i < pose.size(); ++i) {
                pose[i] += frame.pose[i];
                if (frame.pose[i] && (pose[i] < minimum[i] || pose[i] > maximum[i]))
                    throw std::runtime_error("недостаточно хода сустава для жеста");
            }
            motion.push_back({frame.time, pose});
        }
    } else {
        for (double bearing : bearings) {
            const Pose target = pointing_pose(initial, bearing);
            const auto& from = motion.back();
            const double arrival = from.time + move_duration(from.pose, target);
            motion.push_back({arrival, target});
            holds.push_back(motion.size() - 1);
            motion.push_back({arrival + hold, target});
        }
        const auto& from = motion.back();
        motion.push_back({from.time + move_duration(from.pose, initial), initial});
    }

    Command msg{};
    float weight = 0;
    auto write = [&] {
        msg.motor_cmd().at(overlay_weight).q(weight);
        return publisher.Write(msg);
    };
    bool complete = false;
    size_t segment = 1, reached = 0;
    auto started = Clock::now();
    Pose measured{};
    pollfd input{STDIN_FILENO, POLLIN, 0};
    for (;;) {
        double t = std::chrono::duration<double>(Clock::now() - started).count();
        if (interrupted || poll(&input, 1, 0) != 0 || !feedback.read(measured)) break;
        while (segment + 1 < motion.size() && t > motion[segment].time) ++segment;
        const auto& from = motion[segment - 1];
        const auto& to = motion[segment];
        if (reached < holds.size() && segment - 1 == holds[reached]) {
            double error = 0;
            for (size_t i = 0; i < motors.size(); ++i)
                error = std::max(error, std::abs(to.pose[i] - measured[i]));
            if (error <= 0.18) ++reached;
        }
        const double phase = std::clamp((t - from.time) / (to.time - from.time), 0.0, 1.0);
        const double blend = clip ? phase : smooth_step(phase);
        for (size_t i = 0; i < motors.size(); ++i) {
            auto& cmd = msg.motor_cmd().at(motors[i]);
            cmd.q(from.pose[i] + blend * (to.pose[i] - from.pose[i]));
            cmd.kp(60.0f);
            cmd.kd(1.5f);
            cmd.dq(0);
            cmd.tau(0);
        }
        weight = std::min(1.0, t / 0.4);
        if (!write()) break;
        if (t >= motion.back().time) { complete = true; break; }
        std::this_thread::sleep_for(20ms);
    }
    // Hand control back to the built-in controller, also on cancel/stale state.
    do {
        weight = std::max(0.0f, weight - 0.05f);
        if (!write()) complete = false;
        std::this_thread::sleep_for(20ms);
    } while (weight > 0);
    if (!complete) throw std::runtime_error("показ был прерван");
    if (reached != holds.size()) throw std::runtime_error("по данным суставов H1 не достиг позы показа");
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 1 && std::string(argv[1]) == "--compare") {
            if (argc != 4) throw std::invalid_argument("--compare требует два угла");
            const Pose home{};
            const Pose first = pointing_pose(home, parse_degrees(argv[2]));
            const Pose second = pointing_pose(home, parse_degrees(argv[3]));
            std::cout.precision(12);
            const double at_first = preview_segment(0, home, first);
            const double at_second = preview_segment(at_first + hold, first, second);
            preview_segment(at_second + hold, second, home);
            return 0;
        }
        const bool retry_go = argc == 4 && std::string(argv[3]) == "--lowstate-go";
        if (argc != 3 && !retry_go)
            throw std::invalid_argument("h1_point <interface|--plan|--preview> <degrees> или --probe <interface>");
        const std::string mode = argv[1];
        const bool probe = mode == "--probe";
        const bool proact = mode == "--proact";
        const Frames* clip = nullptr;
        if (mode == "--clip" || mode == "--preview-clip") {
            const std::string name = argv[2];
            if (name == "greeting") clip = &zdravstvuyte;
            else if (name == "speech_emphasis") clip = &invitation;
            else throw std::invalid_argument("неизвестная запись жеста");
            if (mode == "--preview-clip") {
                std::cout.precision(12);
                for (const auto& frame : *clip) {
                    std::cout << frame.time;
                    for (double q : frame.pose) std::cout << ' ' << q;
                    std::cout << '\n';
                }
                return 0;
            }
        }
        std::vector<double> bearings;
        if (mode == "--points") {
            std::istringstream input(argv[2]);
            std::string arg;
            while (std::getline(input, arg, ',')) bearings.push_back(parse_degrees(arg));
            if (bearings.empty()) throw std::invalid_argument("нет направлений показа");
        } else if (!probe && !clip && !proact) bearings.push_back(parse_degrees(argv[2]));
        const double degrees = bearings.empty() ? 0.0 : bearings.front();
        if (std::string(argv[1]) == "--plan") {
            for (double q : pointing_pose(Pose{}, degrees)) std::cout << q << ' ';
            std::cout << '\n';
            return 0;
        }
        if (std::string(argv[1]) == "--preview") {
            const Pose target = pointing_pose(Pose{}, degrees);
            const double duration = move_duration(Pose{}, target);
            const double end = 2 * duration + hold;
            for (int frame = 0; ; ++frame) {
                const double t = std::min(frame * 0.02, end);
                const double blend = point_blend(t, duration);
                std::cout << t;
                for (double q : target) std::cout << ' ' << blend * q;
                std::cout << '\n';
                if (t >= end) break;
            }
            return 0;
        }
        for (int sig : {SIGINT, SIGTERM, SIGHUP}) std::signal(sig, interrupt);
        std::signal(SIGPIPE, SIG_IGN);
        const char* network = (probe || proact) ? argv[2] : (clip || mode == "--points") ? "eth0" : argv[1];
        int status = retry_go ? run<unitree_go::msg::dds_::LowState_>(network, bearings, clip, probe, proact)
                              : run<unitree_hg::msg::dds_::LowState_>(network, bearings, clip, probe, proact);
        if (status != no_state || interrupted) return status;
        if (retry_go) throw std::runtime_error("нет свежего состояния H1 в rt/lowstate (HG и GO)");
        // The onboard SDK crashes when ChannelFactory is initialized again after Release.
        // Keep the original probe/motion arguments and SSH pipes across exec.
        ChannelFactory::Instance()->Release();
        if (interrupted) return 1;
        execl("/proc/self/exe", argv[0], argv[1], argv[2], "--lowstate-go", static_cast<char*>(nullptr));
        throw std::system_error(errno, std::generic_category(), "не удалось запустить проверку GO");
    } catch (const std::exception& e) {
        std::cerr << "H1: " << e.what() << '\n';
        return 1;
    }
}
