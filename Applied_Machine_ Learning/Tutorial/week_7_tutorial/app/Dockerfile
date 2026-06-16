# Use a lightweight Python 3.11 base image.
# This gives the container a minimal Python environment without unnecessary extra tools.
FROM python:3.11-slim

# Set the working directory inside the container to /app.
# All following commands will run from this folder.
WORKDIR /app

# Copy only the dependency list into the container first.
# This allows Docker to cache the dependency installation layer.
COPY requirements.txt .

# Install all Python packages listed in requirements.txt.
# --no-cache-dir keeps the image smaller by not storing pip's download cache.
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application files into the container.
# This includes app.py and the model folder.
COPY . .

# Document that the application will listen on port 8080.
# Cloud Run commonly expects services to listen on this port.
EXPOSE 8080

# Start the Python application when the container runs.
# This command is executed at runtime, not during image build.
CMD ["python", "app.py"]