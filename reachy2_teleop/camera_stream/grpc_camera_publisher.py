import time
from concurrent import futures
import cv2
import grpc
import camera_pb2
import camera_pb2_grpc


class CameraServicer(camera_pb2_grpc.CameraServiceServicer):
    def StreamFrames(self, request, context):
        device_idx = request.device_index
        quality = request.jpeg_quality if 1 <= request.jpeg_quality <= 100 else 80

        cap = cv2.VideoCapture("/dev/video0")
        if not cap.isOpened():
            context.abort(grpc.StatusCode.NOT_FOUND, f"Cannot open USB camera {device_idx}")

        encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), quality]

        try:
            while context.is_active():
                ret, frame = cap.read()
                if not ret:
                    context.abort(grpc.StatusCode.INTERNAL, "Failed to read frame from camera")

                success, buffer = cv2.imencode(".jpg", frame, encode_param)
                if not success:
                    continue

                height, width = frame.shape[:2]
                yield camera_pb2.Frame(
                    image_data=buffer.tobytes(),
                    timestamp_ns=time.time_ns(),
                    width=width,
                    height=height,
                )
        finally:
            cap.release()


def serve():
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    camera_pb2_grpc.add_CameraServiceServicer_to_server(CameraServicer(), server)
    server.add_insecure_port("[::]:50051")
    server.start()
    print("USB Camera gRPC publisher running on port 50051...")
    server.wait_for_termination()


if __name__ == "__main__":
    serve()