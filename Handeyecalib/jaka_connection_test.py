# -*- coding: utf-8 -*-  
import sys  
import time        
import jkrc  
  
robot = jkrc.RC("192.168.1.106")#返回一个机器人对象  
ret = robot.login()#登录  
ret = robot.get_tcp_position()  
if ret[0] == 0:  
    print("the tcp position is :",ret[1])  # (0, [-51.816961, -443.990844, 466.06083, -1.6369959322847558, 1.4374763499149963, 2.6833361079396036]) 输出是弧度

else:  
    print("some things happend,the errcode is: ",ret[0])  
robot.logout()  #登出


