import cv2
import grpc
import numpy as np
import camera_pb2
import camera_pb2_grpc


def run():
    with grpc.insecure_channel("reachy2.cels.anl.gov:50052") as channel:
        stub = camera_pb2_grpc.CameraServiceStub(channel)
        request = camera_pb2.StreamRequest(device_index=0, jpeg_quality=80)

        for frame_msg in stub.StreamFrames(request):
            np_arr = np.frombuffer(frame_msg.image_data, np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

            cv2.imshow("gRPC USB Camera Stream", img)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()


if __name__ == "__main__":
    run()
