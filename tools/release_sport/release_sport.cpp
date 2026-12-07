// Checks / releases the Go2 motion service (sport_mode) so that rt/lowcmd is the only command source.
// WARNING: "release" drops the joint torques: the robot goes limp. Robot must hang in the harness.
//   ./release_sport <domain> <iface> [check|release]     (default action: check = read only)
#include <iostream>
#include <string>
#include <thread>
#include <chrono>
#include <unitree/robot/channel/channel_factory.hpp>
#include <unitree/robot/b2/motion_switcher/motion_switcher_client.hpp>

using namespace unitree::robot;
using namespace unitree::robot::b2;

// returns true if a motion service is active
static bool active(MotionSwitcherClient& msc) {
  std::string form, name;
  int32_t ret = msc.CheckMode(form, name);
  std::cout << "CheckMode ret=" << ret << " form='" << form << "' name='" << name << "'" << std::endl;
  return ret == 0 && !name.empty();
}

int main(int argc, char** argv) {
  if (argc < 3) {
    std::cout << "usage: " << argv[0] << " <domain> <iface> [check|release]" << std::endl;
    return 1;
  }
  int domain = std::stoi(argv[1]);
  std::string iface = argv[2];
  std::string action = argc > 3 ? argv[3] : "check";

  ChannelFactory::Instance()->Init(domain, iface);
  MotionSwitcherClient msc;
  msc.SetTimeout(10.0f);
  msc.Init();

  bool a = active(msc);
  if (action != "release") {
    std::cout << (a ? "A motion service is ACTIVE (not released)." : "No motion service active (released).") << std::endl;
    return 0;
  }
  for (int i = 0; i < 5 && a; ++i) {
    int32_t ret = msc.ReleaseMode();
    std::cout << "ReleaseMode ret=" << ret << std::endl;
    std::this_thread::sleep_for(std::chrono::seconds(1));
    a = active(msc);
  }
  std::cout << (a ? "STILL ACTIVE after 5 tries." : "Released.") << std::endl;
  return a ? 2 : 0;
}
