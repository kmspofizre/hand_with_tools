"""ROS 2 simulation node and the local HTTP viewer. No serial hardware."""
import json
import os
import threading
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit

import mujoco as mj
import numpy as np
from .geometry import ROOT
from .player import Player
from .replay import verification

def make_ros(player):
    import rclpy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from std_srvs.srv import Trigger
    rclpy.init()
    node=rclpy.create_node('hand_mvp')
    js=node.create_publisher(JointState,'/joint_states',5)
    status=node.create_publisher(String,'/hand/state',5)
    names=[player.scene.m.joint(i).name for i in range(6)]
    def emit():
        s=player.state()
        point=JointState()
        point.header.stamp=node.get_clock().now().to_msg()
        point.name=names
        point.position=np.deg2rad(s['joints']).tolist()
        js.publish(point)
        s['step_name']=s.pop('stages')[s['stage']]['name']
        status.publish(String(data=json.dumps(s,ensure_ascii=False)))
    def command(msg):
        try:player.command(json.loads(msg.data))
        except (KeyError,ValueError,TypeError) as err:node.get_logger().warning(str(err))
    node.create_subscription(String,'/hand/command',command,10)
    def handler(action):
        def run(req,res):
            player.command({"action":action})
            res.success=True;res.message=action
            return res
        return run
    for name in ['play','pause','reset']:node.create_service(Trigger,'/hand/'+name,handler(name))
    node.create_timer(.05,emit)
    player.ros=True
    return node

class Handler(BaseHTTPRequestHandler):
    def log_message(self,*a):pass
    def send(self,data,kind="application/json",status=200):
        if not isinstance(data,bytes):
            data=json.dumps(data,ensure_ascii=False,allow_nan=False).encode()
        self.send_response(status)
        self.send_header("Content-Type",kind)
        self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.end_headers()
        try:self.wfile.write(data)
        except (BrokenPipeError,ConnectionResetError):pass

    def do_GET(self):
        p=self.server.player
        route=urlsplit(self.path).path
        if route=="/state":self.send(p.state())
        elif route=="/health":self.send({"ok":True,"ros":p.ros,"mujoco":mj.__version__,"stl":68})
        elif route=="/verification":
            self.send(verification())
        elif route=="/contact":self.send(p.report)
        elif route=="/frame.jpg":self.send(p.frame(),"image/jpeg")
        elif route in ("/","/app.js","/style.css"):
            name=route[1:] or "index.html"
            typ={"/":"text/html","/app.js":"text/javascript","/style.css":"text/css"}[route]
            self.send((ROOT/"web"/name).read_bytes(),typ+"; charset=utf-8")
        else:self.send_error(404)

    def do_POST(self):
        if self.path!="/command":return self.send_error(404)
        if self.headers.get_content_type()!="application/json":return self.send_error(415)
        if "Origin" in self.headers and urlsplit(self.headers["Origin"]).netloc!=self.headers.get("Host"):
            return self.send_error(403)
        try:
            n=int(self.headers.get("Content-Length","0"))
            if not 0<n<=2048:raise ValueError("length")
            self.send(self.server.player.command(json.loads(self.rfile.read(n))))
        except (TypeError,KeyError,ValueError,OverflowError) as err:self.send({"error":str(err)},status=400)

def main():
    import rclpy
    from rclpy.executors import ExternalShutdownException
    p=Player()
    p.frame()
    srv=ThreadingHTTPServer(("0.0.0.0",8080),Handler)
    srv.player=p
    node=make_ros(p)
    thread=threading.Thread(target=srv.serve_forever,daemon=True)
    thread.start()
    print(f"SO-101 E • MuJoCo {mj.__version__} • ROS 2 {os.getenv('ROS_DISTRO')} • :8080")
    try:rclpy.spin(node)
    except (KeyboardInterrupt,ExternalShutdownException):pass
    finally:
        srv.shutdown();srv.server_close();node.destroy_node()
        if rclpy.ok():rclpy.shutdown()
        p.close()

if __name__=="__main__":main()
