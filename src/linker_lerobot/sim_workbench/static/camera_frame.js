// Decode off-screen so loading or decoding errors leave the last frame visible.
export async function decodeCameraFrame(blob) {
  if (typeof createImageBitmap === "function") return createImageBitmap(blob);
  const image = new Image();
  const url = URL.createObjectURL(blob);
  try {
    image.src = url;
    await image.decode();
    return image;
  } finally {
    URL.revokeObjectURL(url);
  }
}

export function drawCameraFrame(canvas, frame) {
  const context = canvas.getContext("2d", { alpha: false });
  // Assigning even the existing width/height clears the backing store.
  if (canvas.width !== frame.width) canvas.width = frame.width;
  if (canvas.height !== frame.height) canvas.height = frame.height;
  context.drawImage(frame, 0, 0);
}
