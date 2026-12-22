"""Publishes the cost map of the role of a robot (nav_msgs/OccupancyGrid).

The 'role_layer' of the global_costmap (config/nav2_<role>.yaml) is a StaticLayer that reads
it. The map is fixed, so it is published once with transient_local QoS, like map_server.
"""
import rclpy
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy

from escondite_ri.role_costmap_logic import load_map, role_costs, to_occupancy_data

# The second topic is the one read by the role_layer: in Jazzy the costmap lives in the
# namespace /<robot>/global_costmap and Nav2 does not add the robot's one to the map_topic
# of each layer. The first one is for RViz2 and other nodes.
TOPICS = ('role_costmap', 'global_costmap/role_costmap')


class RoleCostmapNode(Node):
    '''
    Computes the costs of the role at startup and publishes them once.

    Attributes:
    ------------------
    pubs: publishers of TOPICS (they must stay alive to serve late subscribers).
    '''

    def __init__(self) -> None:
        '''
        Read the parameters, compute the costs and publish them.

        Parameters:
        ------------------
        None.

        Return:
        -----------
        None.
        '''
        super().__init__('role_costmap')
        role = self.declare_parameter('role', 'seeker').value
        map_path = self.declare_parameter('map', '').value
        max_cost = int(self.declare_parameter('max_cost', 80).value)
        near_m = float(self.declare_parameter('near_m', 0.35).value)
        far_m = float(self.declare_parameter('far_m', 1.5).value)
        center_weight = float(self.declare_parameter('center_weight', 0.4).value)
        if not map_path:
            raise RuntimeError('Missing parameter: map (path to the .yaml)')

        state, info = load_map(map_path)
        costs = role_costs(state, info['resolution'], role, max_cost, near_m, far_m,
                           center_weight)

        msg = OccupancyGrid()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.info.resolution = float(info['resolution'])
        msg.info.height, msg.info.width = costs.shape
        msg.info.origin.position.x = float(info['origin'][0])
        msg.info.origin.position.y = float(info['origin'][1])
        msg.info.origin.orientation.w = 1.0
        msg.data = to_occupancy_data(costs)

        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                         reliability=ReliabilityPolicy.RELIABLE)
        self.pubs = [self.create_publisher(OccupancyGrid, topic, qos) for topic in TOPICS]
        for pub in self.pubs:
            pub.publish(msg)
        self.get_logger().info(f'Cost map of the {role} published (maximum {max_cost})')


def main() -> None:
    '''
    Run the node until it is stopped.

    Parameters:
    ------------------
    None.

    Return:
    -----------
    None.
    '''
    rclpy.init()
    node = RoleCostmapNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
