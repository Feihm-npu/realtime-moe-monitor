# Real-Time MoE Monitor Backend

This README provides information about the backend of the Real-Time MoE Monitor application, which utilizes a Mixture of Experts (MoE) model for real-time classification and monitoring of expert usage.

## Overview

The backend is built using FastAPI (or Flask) and serves as an API for the frontend application. It handles incoming prompts, processes them using the MoE model, and returns the model's output along with expert usage statistics.

## Project Structure

- `app.py`: Main entry point for the backend application. Sets up the server and defines API endpoints.
- `model_wrapper.py`: Contains logic for loading the model and handling inference requests.
- `mini_routing_qwen.py`: Implements the MoE model and routing logic, including statistics collection.
- `routing_monitor.py`: Responsible for monitoring and logging expert usage statistics.
- `requirements.txt`: Lists Python dependencies required for the backend application.
- `pyproject.toml`: Manages project dependencies and configurations.
- `Dockerfile.backend`: Instructions for building a Docker image for the backend application.
- `README.md`: Documentation for the backend.

## Setup Instructions

1. **Clone the Repository**
   ```bash
   git clone <repository-url>
   cd realtime-moe-monitor/backend
   ```

2. **Create a Virtual Environment**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows use `venv\Scripts\activate`
   ```

3. **Install Dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Run the Application**
   ```bash
   python app.py
   ```

## API Usage

### Endpoint: `/api/prompt`

- **Method**: POST
- **Description**: Submits a prompt to the model and retrieves the output along with expert usage statistics.
- **Request Body**:
  ```json
  {
    "prompt": "Your input prompt here"
  }
  ```
- **Response**:
  ```json
  {
    "output": "Model output here",
    "expert_usage": {
      "expert_id": {
        "frequency": 10,
        "average_gate": 0.75
      }
    }
  }
  ```

## Docker

To run the backend in a Docker container, use the following command:

```bash
docker build -t realtime-moe-backend -f Dockerfile.backend .
docker run -p 8000:8000 realtime-moe-backend
```

## Contributing

Contributions are welcome! Please submit a pull request or open an issue for any enhancements or bug fixes.

## License

This project is licensed under the MIT License. See the LICENSE file for details.