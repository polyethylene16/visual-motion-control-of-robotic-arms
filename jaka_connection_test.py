# -*- coding: utf-8 -*-  
import sys  
import time        
import jkrc  
_RC_ADDRESS = "192.168.1.106"
onoff = ['off','on']  

robot = jkrc.RC(_RC_ADDRESS)#返回一个机器人对象  
ret = robot.login()#登录  
ret = robot.get_tcp_position()  
if ret[0] == 0:  
    print("the tcp position is :",ret[1])  # (0, [-51.816961, -443.990844, 466.06083, -1.6369959322847558, 1.4374763499149963, 2.6833361079396036]) 输出是弧度

else:  
    print("some things happend,the errcode is: ",ret[0])  

ret = robot.get_robot_state()
if(ret[0] == 0):
    print(f"急停：{onoff[ret[1][0]]}")
    print(f"上电：{onoff[ret[1][1]]}")
    print(f"伺服使能：{onoff[ret[1][2]]}")

else:
    print("some things happend,the errcode is: ",ret[0])  


robot.power_on()
robot.enable_robot()

robot.logout()  #登出

# 获取控制器IP
# get_controller_ip()

# power_on,power off, shut_down
# login,logout
# enable_robot,disable_robot


# Robot Motion Related Function 机器人运动函数

# joint_move(joint_pos,move_mode,is_block,speed,acc)
# move_mode:0 绝对运动 1:相对运动

# linear_move 输入同上,多个tol 即终点误差
# circular_move(end_pos,mid_pos,move_mode,is_block,speed,acc,tol)



# 机器人设置和获取信息相关函数
# get_tcp_position()
# get_joint_position() 获取六个关节角度值
# set_user_frame_data(id,user_frame,name)
# id:1-15 0是基坐标系
# user_frame:[x,y,z,rx,ry,rz]
# name:用户坐标系别名
# 返回(0|1,id,tcp)
# get_user_frame_data(id)
# 返回(0|1,id,tcp)
# tcp:用户坐标系参数[x,y,z,rx,ry,rz]
# get_user_frame_id() 查询当前使用的用户坐标系ID
# set_user_frame_id(id) 设置当前使用的用户坐标系ID

# 工具坐标系
# get_tool_id()
# set_tool_id(id)
# get_tool_data()
# set_tool_data(id,tcp,name)
