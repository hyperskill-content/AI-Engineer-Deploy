## Table of Contents

- [Introduction](#introduction)
- [Learning Outcomes](#learning-outcomes)
- [Project Structure](#project-structure)
- [Tasks](#tasks)
  - [Task One — API Endpoint](tasks/task_1.md)
  - [Task Two — Refactor to Cloud Services](tasks/task_2.md)
  - [Task Three — Production-ready Docker Image](tasks/task_3.md)
  - [Task Four — Deployment to AWS](tasks/task_4.md)
- [Deliverables](#deliverables)
- [Useful Resources](#useful-resources)
- [Contributing](#contributing)
- [The Flow](#the-flow)

## **Introduction**

There are various ways of deploying LLM applications depending on your needs: for pre-trained models, hosted APIs (e.g., OpenAI) offer instant setup and minimal infrastructure. If you are deploying your own fine-tuned models, you would need a GPU-powered server (either cloud-based or local) to serve your inference endpoints.

As you know, frameworks like LangChain help you orchestrate your LLM applications, and others like FastAPI let you expose clean, RESTful API endpoints. Typically, you package your code in a Docker image and use Kubernetes or a serverless platform (like AWS Lambda) to run it, enabling automatic scaling with demand. In this task, this is what you will work on.

You already have an LLM app that is prepared for production. You did monitoring, evaluation, refined your prompts, cost management, and even added guardrails. Now, you will add an API endpoint, containerize the app, and deploy it to AWS. This way, your app will be ready for everyone else to use.

---

## **Setup**

This project uses [uv](https://docs.astral.sh/uv/) for Python package management. Follow these steps to get started:

### Prerequisites

1. Install uv:
   ```bash
   # On macOS and Linux
   curl -LsSf https://astral.sh/uv/install.sh | sh

   # On Windows
   powershell -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```

2. Verify installation:
   ```bash
   uv --version
   ```

### Installation

1. Clone the repository:
   ```bash
   git clone <repository-url>
   cd AI-Engineer-Deploy/starter_code
   ```

2. Install dependencies using `uv`:
   ```bash
   uv sync
   ```

   This will:
   - Create a virtual environment in `.venv/`
   - Install all dependencies from `pyproject.toml`
   - Generate/update the `uv.lock` file for reproducible builds

3. Set up environment variables:
   ```bash
   cp .env.sample .env
   # Edit .env with your API keys and configuration
   ```

### Running the Application

The assistant runs as a FastAPI web service. Start it from `starter_code/`:

```bash
uv run python main.py
```

The server listens on `http://localhost:8000` and reloads when code changes. Interactive API docs are at `http://localhost:8000/docs`.

The app uses managed cloud services, configured in `.env` (see `.env.sample`):

- **Qdrant Cloud** holds the smartphone catalog. Set `QDRANT_URL` to the cluster endpoint and `QDRANT_API_KEY` to its API key. The first question that needs the catalog creates the `smartphones` collection and embeds the catalog; later runs reuse it.
- **Redis Cloud** stores chat history. Set `REDIS_URL` to the database connection string (`redis://<username>:<password>@<public_endpoint>:<port>/0`).
- **Langfuse Cloud** holds the traces and the prompts. Set `LANGFUSE_BASE_URL=https://cloud.langfuse.com` and the project's public and secret keys.

The app loads the `context_system_prompt` and `review_system_prompt` chat prompts from Langfuse at startup, so a new Langfuse project needs them first. To copy them from another Langfuse project (for example a self-hosted one), set the `SOURCE_LANGFUSE_*` variables and run:

```bash
uv run python scripts/copy_langfuse_prompts.py
```

The same variables can point at local services instead (`http://localhost:6333` with no Qdrant key, `redis://localhost:6380/0`, `http://localhost:3000`).

Send a question to the `/ask` endpoint:

```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"user_input": "Compare the Samsung Galaxy S23 Ultra and the iPhone 14 Pro", "user_id": "James", "session_id": "session-123"}'
```

The response contains the answer and whether the input guardrail blocked the question:

```json
{"response": "The Samsung Galaxy S23 Ultra offers...", "blocked": false, "user_id": "James", "session_id": "session-123"}
```

Requests with the same `session_id` share chat history (kept in Redis for one hour). `GET /health` returns `{"status": "ok"}` when the service is up.

If your IDE (VS Code, PyCharm) isn't recognizing the environment or you need to use tools that aren't uv-aware, activate the virtual environment manually:
```bash
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate  # On Windows

# Run the application
python main.py
```

### Running with Docker

The `Dockerfile` in `starter_code/` builds a production image: a multi-stage build on the uv base image, a non-root user, and Gunicorn managing two Uvicorn workers. Build and run it from `starter_code/`:

```bash
docker build -t hypersite:latest .
docker run --env-file .env -p 8000:8000 hypersite:latest
```

The image contains no secrets (`.dockerignore` keeps `.env` out of the build), so the environment variables are passed at runtime with `--env-file`. Docker reads that file literally: write values without quotes (`LANGFUSE_BASE_URL=https://cloud.langfuse.com`, not `LANGFUSE_BASE_URL="..."`) and without trailing comments, or the quotes become part of the value.

The image is about 750 MB uncompressed. Most of it is the Python dependencies (NeMo Guardrails pulls in onnxruntime, pandas and numpy).

### Deploying to AWS EC2

The published image is `ghcr.io/bradenlimb/ai-engineer-deploy:latest` (public, built for linux/amd64 and linux/arm64). To run it on an EC2 instance:

1. Launch an Ubuntu instance (free-tier type such as `t3.micro`) with a security group that allows SSH (port 22) from your IP and HTTP (port 80) from anywhere.
2. Copy the setup script and your env file (unquoted `KEY=value` lines) to the instance:

   ```bash
   scp -i /path/to/key.pem starter_code/scripts/setup_ec2.sh .env ubuntu@<EC2_PUBLIC_IP>:~
   ```

3. Connect and run the script:

   ```bash
   ssh -i /path/to/key.pem ubuntu@<EC2_PUBLIC_IP>
   bash setup_ec2.sh
   ```

The script adds a 2 GiB swap file (the two Gunicorn workers use about 650 MB under load, which is tight on a 1 GB instance), installs Docker Engine, pulls the image and runs it with `--restart always`, mapping port 80 on the instance to port 8000 in the container. Rerun it to deploy a newer image.

The API is then available at `http://<EC2_PUBLIC_IP>/ask`, with docs at `http://<EC2_PUBLIC_IP>/docs`. The public IP changes if the instance is stopped and started.

### Running the Tests

The tests run offline (no LLM, Langfuse, Redis or Qdrant needed):

```bash
uv run pytest
```

### Adding New Dependencies

To add new packages to the project:

```bash
uv add <package-name>
```

For development dependencies:

```bash
uv add --dev <package-name>
```

### Managing Environment Variables

When adding new environment variables to your project:

1. **Always update `.env.sample`** with the new variable names (without actual values):
   ```bash
   # Example: Adding a new service
   NEW_SERVICE_API_KEY="<your-api-key-here>"
   NEW_SERVICE_BASE_URL="<service-url>"
   ```

2. **Do not remove `.env.sample`** - This file serves as a template for other developers and documents all required environment variables for the project.

3. **Add descriptive comments** in `.env.sample` to explain what each variable is used for, especially if it's not immediately obvious.

### Documenting Code Structure Changes

If you modify the default application structure or change how the application runs:

1. **Update this README** with the new run instructions in the "Running the Application" section above.

2. **Document any new directories or files** in the "Project Structure" section.

3. **Explain the reasoning** for structural changes in your Pull Request description so reviewers understand the architectural decisions.

Examples of changes that require documentation updates:
- Moving code from `main.py` into modular files under `src/`
- Introducing new entry points (e.g., `app.py`, `cli.py`)
- Adding configuration files or changing how configuration is loaded
- Creating new directories for components, utilities, or services

## **Learning Outcomes**

We cover deploying LLM applications in a production-ready environment. You'll use tools and services like FastAPI for creating REST API endpoints, Docker for containerization, SaaS providers for various services, and AWS Cloud to ship and share what you've been building.

## **Project Structure**

Here are the main directories and files in this repo:

```markdown
├── images
│   ├── AWS.png
│   ├── langfuse.png
│   ├── litellm.png
│   ├── qdrant.png
│   ├── redis.png
│   └── UI.png
├── starter_code
│   ├── config
│   │   ├── config.yml
│   │   └── prompts.yml
│   ├── datasets
│   │   └── smartphones.json
│   ├── scripts
│   │   ├── copy_langfuse_prompts.py   # Copies the prompts to a new Langfuse project
│   │   └── setup_ec2.sh               # Installs Docker on EC2 and runs the image
│   ├── tests
│   │   ├── test_api.py
│   │   ├── test_assistant.py
│   │   ├── test_copy_langfuse_prompts.py
│   │   └── test_vector_store.py
│   ├── .dockerignore      # Files kept out of the Docker image
│   ├── .env.sample
│   ├── Dockerfile         # Production image (Gunicorn + Uvicorn workers)
│   ├── assistant.py       # LLM logic for one conversation turn (guardrails, chains, tool, history)
│   ├── main.py            # FastAPI app with the POST /ask endpoint
│   ├── schemas.py         # Pydantic request and response models
│   ├── vector_store.py    # Qdrant product database, built on first use
│   ├── pyproject.toml
│   └── uv.lock
├── tasks
│   ├── task_1.md
│   ├── task_2.md
│   ├── task_3.md
│   └── task_4.md
├── CONTRIBUTING.md
└── README.md
```

## **Tasks**

The project is divided into various tasks that you need to complete. The tasks are located in the tasks folder of the repository. Each task includes all the necessary objectives, suggested development steps, deliverables, and useful resources. Here's a brief overview of each task:

- **Task One — API Endpoint:** Create a REST API endpoint with FastAPI that handles `POST` requests and returns a response from the LLM.
- **Task Two — Refactor to Cloud Services**: Use SaaS providers for your vector store, Redis, and Langfuse, instead of self-hosting them.
- **Task Three  — Production-ready Docker Image**: Containerize the FastAPI application using Docker to ensure it runs consistently across different environments.
- **Task Four — Deployment to AWS**: Deploy the application to AWS using AWS EC2 Instances.

This project starts from a solution stored in the `/starter_code` directory. The tasks of this project should be completed based on the provided code.
## **Useful Resources**

Each task contains a collection of resources that will be helpful for you as you solve the task. There are links to topics in Hyperskill, documentation, and other helpful tutorials that you can use. You may not always need to use all the provided resources if you're already familiar with the concepts. In addition to the provided resources, you can always discuss with your teammates and experts. You can use various channels—GitHub Issues, GitHub Discussions, PRs, or Discord.

## **Deliverables**

Each task contains a set of deliverables that bring you close to achieving the final goal. The final product is an LLM application that is accessible from anywhere, and a Docker image for your application in a public container registry of your choice (you can still delete it afterward). Add the link to the image in the About section of the repo found on the right side of the repo page. 

## **Contributing**

All discussions and bug reports must be done via GitHub Issues, while code review is done via GitHub Pull Requests. For more information, see the [CONTRIBUTING.md](CONTRIBUTING.md) file.

## **The Flow**
Fork → Clone → Branch → Implement → PR → Review

* Fork this repo to your own GitHub account
* Create a new branch for each task (e.g., task-1) if applicable (if there is any code that has to be implemented)
* Implement the solution based on the markdown descriptions
* Push the branch to the forked repo
* Create a Pull Request from the fork back to the main repo
* We will review the PR and provide feedback through GitHub
