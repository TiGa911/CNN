import sys
import time
import zmq

context = zmq.Context()
socket = context.socket(zmq.REP)
socket.bind("tcp://*:5555")

message = []
message = socket.recv_string()

if message == "request":
    print(f"Received1: {message}")
    # send_message = "40000,40000,40000,40000,40000,40000"
    send_message = "0,0,0,0,0,-2000"
    # socket.send_string(f"Python received: {send_message}")
    socket.send_string(send_message)

    message = []
    while True:
        message = socket.recv_string()
        print(f"message1是{message}")
        if message == "request":
            str0 = "0,0,0,0,0,0"
            socket.send_string(str0)
            print(f"电机已执行完毕。")
            # time.sleep(0.5)
            break

    # for i in range(3):
    #     file_path = 'D://adjust_RL_3//env//spot_location_rt.txt'
    #     with open(file_path, 'r') as file:
    #         lines = file.readlines()
    #         print(lines)
    #     time.sleep(0.5)

