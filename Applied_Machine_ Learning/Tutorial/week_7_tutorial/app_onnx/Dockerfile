# Use a lightweight Python 3.11 base image to keep the container small.
FROM python:3.11-slim

# Set the working directory inside the container to /app.
WORKDIR /app

# Copy the dependency list first so Docker can cache the package installation step.
COPY requirements.txt .

# Install the required Python packages for ONNX inference and the Flask API.
RUN pip install --no-cache-dir -r requirements.txt

# Copy the application code and model files into the container.
COPY . .

# Expose port 8080 because Cloud Run sends requests to this port.
EXPOSE 8080

# Start the Flask inference server when the container runs.
CMD ["python", "inference.py"]