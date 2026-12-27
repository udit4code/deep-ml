import numpy as np

def asymmetric_quantize(x: np.ndarray, bits: int = 8):
    """
    Asymmetric uniform quantization.

    Returns q (int array), scale (float), zero_point (int), x_hat (float array).
    Unsigned grid: qmin=0, qmax=2^bits-1.
    """
    # Convert input to float64 to avoid precision loss or overflow during scaling
    x_arr = np.asarray(x, dtype=np.float64)

    # Define unsigned integer grid bounds: [0, 2^bits - 1]
    qmin = 0
    qmax = (1 << bits) - 1

    # Find the dynamic range of the input tensor
    x_min = float(np.min(x_arr))
    x_max = float(np.max(x_arr))

    # Handle degenerate constant inputs (zero span) to prevent division by zero
    if x_max == x_min:
        scale = 1.0
        zero_point = qmin
        q = np.full(x_arr.shape, qmin, dtype=np.int64)
        x_hat = np.full(x_arr.shape, x_min, dtype=np.float64)
        return q, float(scale), int(zero_point), x_hat

    # Step 1: Compute step size (scale) mapping [x_min, x_max] -> [qmin, qmax]
    scale = (x_max - x_min) / (qmax - qmin)

    # Step 2: Compute zero_point so that real value 0.0 aligns with an integer grid point
    zero_point = int(np.clip(np.round(qmin - x_min / scale), qmin, qmax))

    # Step 3: Quantize input onto the integer grid anchored at (x_min -> qmin) and clamp
    q = np.clip(np.round((x_arr - x_min) / scale) + qmin, qmin, qmax).astype(np.int64)

    # Step 4: Dequantize back to float64 using the affine inverse: x_hat = (q - zero_point) * scale
    x_hat = (q.astype(np.float64) - zero_point) * scale

    return q, float(scale), int(zero_point), x_hat