import crobotsdk
import time

# 固定代码
robotsdk = crobotsdk.crobotsdk.CRobotSDK(crobotsdk._get_sdk_lib_path())
print(crobotsdk._get_sdk_lib_path())

# 连接十五部机械臂

dh = crobotsdk.crobotsdk.StdDHParam()
dh.a1 = 0
dh.a2 = 621.415
dh.a3 = 559.515
dh.a4 = 0
dh.a5 = 0
dh.a6 = 0
dh.a7 = 0
dh.d7 = 0
dh.d6 = 115.0
dh.d5 = 119.58
dh.d4 = -164.793
dh.d3 = 0
dh.d2 = 0
dh.d1 = 0



modelsvc = robotsdk.getModelService()
motionService = robotsdk.getMotionService()
fileService = robotsdk.getFileService()



# insMoveL

# s = modelsvc.joint2Position(joints)
# print(s)
print(dh)

# 连接
robot = robotsdk.getRobotService()
is_connect = robot.connect("192.168.1.12")
# robot.setSpeedRatio(40)
# robot.set_speed_ratio(70)
if not is_connect:
    print("Server Connect Failed")
    exit()
else:
    # print("Server has connected")
    # robot.disconnect()
    # exit()
    pass

# 测试FKine

joint = robot.get_current_joint()
print("current_joint: ",joint.body)
print("cfg:",joint.cfg)

pos = robot.get_current_position(1,6)
print("current_pose: ",pos)
# print("cfg:")

# target_pos_gp = robot.get_gp_single(999)
# print(target_pos_gp)
# target_pos = crobotsdk.crobotsdk.RobotPosition()

# target_pos.x = pos[0]
# target_pos.y = pos[1] 
# target_pos.z = pos[2] + 70
# target_pos.rx = pos[3]
# target_pos.ry = pos[4]
# target_pos.rz = pos[5]

# robot.set_gp_single(999,target_pos)

# target_pos_gp = robot.get_gp_single(999)
# print(target_pos_gp)



# target_pos = crobotsdk.crobotsdk.RobotPosition()

# target_pos.x = pos[0]
# target_pos.y = pos[1] 
# target_pos.z = pos[2]+20
# target_pos.rx = pos[3]
# target_pos.ry = pos[4]
# target_pos.rz = pos[5]



# insMoveL = crobotsdk.crobotsdk.InstMoveL()
# insMoveL.param.acc = 1
# insMoveL.param.dec = 1
# insMoveL.param.pl  = 1
# insMoveL.param.speed = 100.0
# insMoveL.target_pos = target_pos
# insMoveL.strategy = crobotsdk.crobotsdk.MoveStrategy.DISTANCE_FIRST

    #   TIME_FIRST : Very Slow
    
    #   DISTANCE_FIRST : Slow
    
    #   POSE_FIRST : Very Fast

# absj.joint.body[0] += 20

# if not motionService.is_available:
#     print("Controller is not support motion service.\n")
#     exit()
robot.clear_error()

# if not robot.servo_power_on():
#     print("Fail to Power on")
# else:
#     print("Servo Power on Success")

robot.set_speed_ratio(70)
robot.set_work_mode(crobotsdk.crobotsdk.RobotMode.MANUAL)

# robot.servo_power_on()
# if not fileService.upload("data/guidanceInst.pro", "guidanceInst.pro"):
#     print("Fail to upload guidanceInst.pro\n")
# if not robot.start_program("guidancePos.pro", 0):
#     print("Fail to start program\n")
# time.sleep(0.2)

# 关节运动
joints = crobotsdk.crobotsdk.JointPosition()
joints.body = [50.99,85.42,79.55,324.43,167.92,-246.96]
joints.cfg = [0,0,0,0]
joints.ext = [0,0,0,0,0,0]
robot.move_j(joints)
time.sleep(0.2)


# while not motionService.is_ready(crobotsdk.crobotsdk.MotionType.INSTRUCTION):
#     time.sleep(5)
# absj = crobotsdk.crobotsdk.InstMoveAbsJ()
# absj.param.acc = 1
# absj.param.dec = 1
# absj.param.pl  = 1
# absj.param.speed = 25.0
# absj.joint.body = [45.99+15,85.42,-49.55,324.43,167.92,-246.96]
# # motionService.move_abs_j(0,absj)
# motionService.move_l(0,insMoveL)

# insMoveL.target_pos.z += 100


# motionService.move_l(0,insMoveL)
# insMoveL.target_pos.z += 50
# motionService.move_l(2,insMoveL)
time.sleep(0.1)
# motionService.finalize(crobotsdk.crobotsdk.MotionType.INSTRUCTION)


while robot.is_moving():
    print("moving")
    time.sleep(1)
print("stopped")
# robot.servo_power_off()
















