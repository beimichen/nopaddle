"""PP-DocLayoutV3 ONNX layout detection (numpy + cv2 + onnxruntime; torch-free).

Import the detector lazily (it pulls onnxruntime); ``nopaddle.models`` does this.
"""

__all__ = ["detector", "postprocess", "overlap"]
