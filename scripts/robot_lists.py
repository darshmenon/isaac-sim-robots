"""Robot USD files used by the picture scripts."""
import os, glob
S = os.path.expanduser("~/isaac_demos/scenes")
ROBOTS = {  # name: usd file
    "op3": S + "/usd_op3/robotis_op3.usda", "omx": S + "/usd_omx/omx_f.usda",
    "spot": S + "/nvidia_robots/BostonDynamics_spot_spot/spot.usd", "go2": S + "/nvidia_robots/Unitree_Go2_go2/go2.usd",
    "ridgeback_ur5": S + "/nvidia_robots/Clearpath_RidgebackUr_ridgeback_ur5/ridgeback_ur5.usd",
    "gen3": S + "/nvidia_robots/Kinova_Gen3_gen3n7_instanceable/gen3n7_instanceable.usd", "tm12": S + "/nvidia_robots/Techman_TM12_tm12/tm12.usd",
    "h1": S + "/nvidia_robots2/h1/h1.usd", "g1": S + "/nvidia_robots2/g1/g1.usd", "a1": S + "/nvidia_robots2/a1/a1.usd", "franka": S + "/nvidia_robots2/franka/franka.usd",
    "jackal": S + "/nvidia_robots2/jackal/jackal.usd", "dingo": S + "/nvidia_robots2/dingo/dingo.usd", "rizon4": S + "/nvidia_robots2/flexiv_rizon4/flexiv_rizon4.usd",
    "crx10": S + "/nvidia_robots2/crx10ial/crx10ial.usd", "shadow_hand": S + "/nvidia_robots2/shadow_hand/shadow_hand.usd",
    "tidybot": S + "/tidybot_usd/tidybot.usda", "ur5e": S + "/usd_ur5e/ur5e.usda", "panda": S + "/usd_panda/panda.usda", "stretch": S + "/usd_stretch/stretch.usda",
    "festo": S + "/nvidia_robots2/festo_cobot/festo_cobot.usd", "create3": S + "/nvidia_robots2/create_3/create_3.usd", "turtlebot3": S + "/nvidia_robots2/turtlebot3_burger/turtlebot3_burger.usd",
    "crazyflie": S + "/nvidia_robots2/cf2x/cf2x.usd", "allegro": S + "/nvidia_robots2/allegro_hand/allegro_hand.usd", "robotiq85": S + "/nvidia_robots2/Robotiq_2F_85_flattened/Robotiq_2F_85_flattened.usd",
}
for _d in sorted(glob.glob(S + "/usd_menagerie/*/")):  # robots converted from MuJoCo Menagerie
    _f = sorted(glob.glob(_d + "*.usda"))
    if _f: ROBOTS["mj_" + os.path.basename(_d.rstrip("/"))] = _f[0]

# more humanoids and drones, loaded from NVIDIA's Isaac asset server by URL (NVIDIA asset terms, credit NVIDIA Isaac Sim, not republished)
_NV = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/"
ROBOTS.update({"neo": _NV + "1X/Neo/Neo.usd", "digit": _NV + "Agility/Digit/digit_v4.usd", "gr1": _NV + "FourierIntelligence/GR-1/GR1_T2.usd", "star1": _NV + "RobotEra/STAR1/star1.usd",
               "phoenix": _NV + "SanctuaryAI/Phoenix/phoenix.usd", "tienkung": _NV + "XHumanoid/Tien%20Kung/tienkung.usd", "px5": _NV + "XiaoPeng/PX5/px5.usd", "h1_hand": _NV + "Unitree/H1/h1_with_hand.usd",
               "g1_hand": _NV + "Unitree/G1/G1_with_hand/g1_29dof_with_hand_rev_1_0.usd", "quadcopter": _NV + "Quadcopter/quadcopter.usd", "ingenuity": _NV + "Ingenuity/ingenuity.usd"})
ROBOTS.update({"anymal_b": _NV + "ANYbotics/anymal_b/anymal.usd", "anymal_c": _NV + "ANYbotics/anymal_c.usd", "anymal_d": _NV + "ANYbotics/anymal_d/anymal.usd", "spot_arm": _NV + "BostonDynamics/spot/spot_with_arm.usd",
               "b2": _NV + "Unitree/B2/b2.usd", "go1": _NV + "Unitree/Go1/go1.usd", "aliengo": _NV + "Unitree/aliengo/aliengo.usd", "laikago": _NV + "Unitree/laikago/laikago.usd"})
ROBOTS.update({"jaco2": _NV + "Kinova/Jaco2/J2N6S300/j2n6s300_instanceable.usd", "rs007l": _NV + "Kawasaki/RS007L/rs007l_onrobot_rg2.usd", "kr210": _NV + "Kuka/KR210_L150/kr210_l150.usd",
               "nex10": _NV + "Yasakaw Motoman/NEX10/NEX10.usd", "limo": _NV + "AgilexRobotics/limo/limo.usd", "festo_cobot": _NV + "Festo/FestoCobot/festo_cobot.usd"})
