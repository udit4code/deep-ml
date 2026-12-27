import numpy as np

def int8_quantize(x: list[float]) -> dict:
    """
    Perform symmetric INT8 quantization on a floating-point array.
    
    Args:
        x: Input list of floating-point values
        
    Returns:
        Dictionary with 'quantized', 'scale', and 'dequantized' keys
    """
    # Step 0 : Convert x to a numpy ndarray of FP32
    x_arr =  np.asarray(x, dtype=np.float32)
    # Step 1 : Find the absolute maximum 
    abs_max = np.max(np.abs(x_arr)) 
    # Step 2: Calculate the scale factor (guard against all-zero inputs)
    # We use 127 instead of 128 to keep the range symmetric : [-127, 127]
    scale_factor = float(abs_max / 127.0) if abs_max > 0 else 1.0
    Z = 0.0 # Zero Factor
    # Step 3: Quantize each value in x 
    # For each value v, we apply round(v / scale_factor) and then, clamp it to an integer in [-127, 127].
    quantized = np.clip(np.round(x_arr / scale_factor), -127, 127).astype(np.int8)
    
    # Step 4: Dequantize each value back to float32
    # For each quantized value q, we 
    dequantized = quantized.astype(np.float32) * scale_factor
    return {
        "quantized" : quantized.tolist(),
        "scale" : round(scale_factor, 6),
        "dequantized" : [round(value, 4) for value in dequantized.tolist()]
    }