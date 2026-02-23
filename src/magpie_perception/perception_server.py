"""
Perception Service Server - Wraps vision models for ROS2
"""

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image
from magpie_msgs.srv import DetectObjects, SegmentObject
from cv_bridge import CvBridge
import numpy as np

# Import existing perception modules
from magpie_perception.label import Label
from magpie_perception.label_owlvit import LabelOWLViT
from magpie_perception.label_owlv2 import LabelOWLv2
from magpie_perception.label_dino import LabelDINO
from magpie_perception.mask_sam2 import MaskSAM2


class PerceptionServer(Node):
    """ROS2 service server wrapping vision models"""
    
    def __init__(self):
        super().__init__('perception_server')
        
        # Declare parameters
        self.declare_parameter('default_model', 'owl-v2')
        self.declare_parameter('confidence_threshold', 0.1)
        
        # Get parameters
        default_model = self.get_parameter('default_model').value
        
        # Initialize models
        self.get_logger().info('Loading vision models...')
        self.bridge = CvBridge()
        
        try:
            self.models = {
                'owl-vit': LabelOWLViT(),
                'owl-v2': LabelOWLv2(),
                'dino': LabelDINO(),
            }
            self.current_model = self.models[default_model]
            self.sam = MaskSAM2()
            
            self.get_logger().info(f'Vision models loaded (default: {default_model})')
        except Exception as e:
            self.get_logger().error(f'Failed to load vision models: {e}')
            raise
        
        # Create services
        self.srv_detect = self.create_service(
            DetectObjects, 'perception/detect_objects', self.detect_objects_callback)
        self.srv_segment = self.create_service(
            SegmentObject, 'perception/segment_object', self.segment_object_callback)
        
        self.get_logger().info('Perception Server initialized')
    
    def detect_objects_callback(self, request, response):
        """Service callback for object detection"""
        try:
            # Convert ROS image to CV2
            cv_image = self.bridge.imgmsg_to_cv2(request.image, desired_encoding='rgb8')
            
            # Run detection
            prompts = request.prompts
            threshold = request.confidence_threshold if request.confidence_threshold > 0 else 0.1
            
            self.get_logger().info(f'Detecting objects with prompts: {prompts}')
            
            # Use the label model
            results = self.current_model.label(
                image=cv_image,
                prompts=prompts,
                threshold=threshold
            )
            
            # Parse results
            response.labels = [r['label'] for r in results]
            response.confidences = [float(r['score']) for r in results]
            
            # Flatten bounding boxes
            bboxes = []
            for r in results:
                box = r['box']
                bboxes.extend([int(box['xmin']), int(box['ymin']),
                             int(box['xmax']), int(box['ymax'])])
            response.bounding_boxes = bboxes
            
            response.success = True
            response.message = f'Detected {len(results)} objects'
            
        except Exception as e:
            response.success = False
            response.message = f'Detection failed: {str(e)}'
            self.get_logger().error(response.message)
        
        return response
    
    def segment_object_callback(self, request, response):
        """Service callback for object segmentation"""
        try:
            # Convert ROS image to CV2
            cv_image = self.bridge.imgmsg_to_cv2(request.image, desired_encoding='rgb8')
            
            # Extract bounding box
            bbox = request.bounding_box
            
            self.get_logger().info(f'Segmenting object at bbox: {bbox}')
            
            # Run SAM2 segmentation
            mask = self.sam.segment(
                image=cv_image,
                bbox=[bbox[0], bbox[1], bbox[2], bbox[3]]
            )
            
            # Convert mask to ROS image
            response.mask = self.bridge.cv2_to_imgmsg(mask.astype(np.uint8), encoding='mono8')
            response.success = True
            response.message = 'Segmentation completed successfully'
            
        except Exception as e:
            response.success = False
            response.message = f'Segmentation failed: {str(e)}'
            self.get_logger().error(response.message)
        
        return response


def main(args=None):
    rclpy.init(args=args)
    node = PerceptionServer()
    
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
