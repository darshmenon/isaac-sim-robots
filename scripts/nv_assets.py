"""Maps our local copies of NVIDIA robot USD files to the NVIDIA server address. The local files are small stubs for many robots (the meshes live in other files on the server),
so Isaac loads these from the server, where every dependency is present. Converted models of our own (usd_op3, usd_omx, tidybot_usd, usd_ur5e and so on) stay local."""
import os
B = "https://omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/4.5/Isaac/Robots/"
MAP = {"spot.usd": "BostonDynamics/spot/spot.usd", "go2.usd": "Unitree/Go2/go2.usd", "ridgeback_ur5.usd": "Clearpath/RidgebackUr/ridgeback_ur5.usd", "gen3n7_instanceable.usd": "Kinova/Gen3/gen3n7_instanceable.usd",
       "tm12.usd": "Techman/TM12/tm12.usd", "a1.usd": "Unitree/A1/a1.usd", "allegro_hand.usd": "AllegroHand/allegro_hand.usd", "cf2x.usd": "Crazyflie/cf2x.usd", "create_3.usd": "iRobot/create_3.usd",
       "crx10ial.usd": "Fanuc/CRX10IAL/crx10ial.usd", "dingo.usd": "Clearpath/Dingo/dingo.usd", "festo_cobot.usd": "Festo/FestoCobot/festo_cobot.usd", "flexiv_rizon4.usd": "Flexiv/Rizon4/flexiv_rizon4.usd",
       "franka.usd": "Franka/franka.usd", "g1.usd": "Unitree/G1/g1.usd", "h1.usd": "Unitree/H1/h1.usd", "jackal.usd": "Clearpath/Jackal/jackal.usd", "Robotiq_2F_85_flattened.usd": "Robotiq/2F-85/Robotiq_2F_85_flattened.usd",
       "shadow_hand.usd": "ShadowHand/shadow_hand.usd", "turtlebot3_burger.usd": "Turtlebot/turtlebot3_burger.usd"}
def resolve(path):
    return B + MAP[os.path.basename(path)] if "/nvidia_robots" in path and os.path.basename(path) in MAP else path
