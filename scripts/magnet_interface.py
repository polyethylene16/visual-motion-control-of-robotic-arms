from pymodbus.client import ModbusSerialClient
from pymodbus.exceptions import ModbusException
from typing import Optional

PORT = "/dev/ttysWK3"
BAUDRATE = 115200
UNIT_ID = 2 
COIL_ADDRESS = 0

_client: Optional[ModbusSerialClient] = None

def magnet_control(state:bool)->bool:
    global _client
    if _client is None:
        try:
            _client = ModbusSerialClient(
                port = PORT,
                baudrate = BAUDRATE,
                parity = "N",
                stopbits = 1,
                bytesize = 8,
                timeout = 1
            )
            if not _client.connect():
                print(f"串口连接失败：{PORT}")
                _client = None
                return False
            print("Modbus初始化成功")
        except Exception as e:
            print("客户端初始化异常")
            _client = None
            return False
        
    try:
        result = _client.write_coil(
            address = COIL_ADDRESS,
            value = state,
            slave = UNIT_ID
        )
        if result.isError():
            print(f"[Error]写入线圈失败：{result}")
            return False
        else:
            print(f"[INFO]磁吸装置已设置：{'吸合(True)'if state else '断开(False)'}")
            return True
    except ModbusException as e:
        print("Modbus通信异常")
    except Exception as e:
        print("控制异常")
        return False
    

def magnet_close()->None:
    global _client
    if _client is not None:
        _client.close()
        _client = None
        print("磁吸模块Modbus连接已关闭")

if __name__ == "__main__":
    magnet_control(0)
    magnet_close()



    


        