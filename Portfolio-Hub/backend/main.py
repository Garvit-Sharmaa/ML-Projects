import os
import json
import shutil
import subprocess
import pathlib
from concurrent.futures import ThreadPoolExecutor
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

app = FastAPI(title="ML Hub Orchestrator")

# Restrict CORS to local Next.js frontend origins
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

BASE_DIR = pathlib.Path(__file__).parent
CONFIG_PATH = os.path.join(BASE_DIR, "projects_config.json")


def get_compose_cmd() -> List[str]:
    """Prefer Docker Compose v2 ('docker compose'), falling back to v1 ('docker-compose')."""
    if shutil.which("docker"):
        try:
            subprocess.check_output(
                ["docker", "compose", "version"],
                stderr=subprocess.DEVNULL,
                timeout=3,
            )
            return ["docker", "compose"]
        except Exception:
            pass
    if shutil.which("docker-compose"):
        return ["docker-compose"]
    raise RuntimeError("Neither 'docker compose' nor 'docker-compose' is available in PATH.")


def load_projects():
    if not os.path.exists(CONFIG_PATH):
        return []
    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


class ProjectInfo(BaseModel):
    id: str
    title: str
    description: str
    directory: str
    type: str
    status_url: Optional[str] = None
    is_running: bool = False


def _check_project_status(project: dict, compose_cmd: Optional[List[str]]) -> ProjectInfo:
    p = dict(project)
    proj_dir = os.path.abspath(os.path.join(BASE_DIR, p["directory"]))
    is_running = False
    if compose_cmd and os.path.exists(proj_dir):
        try:
            output = subprocess.check_output(
                compose_cmd + ["ps", "-q"],
                cwd=proj_dir,
                stderr=subprocess.STDOUT,
                timeout=5,
            )
            if len(output.strip()) > 0:
                is_running = True
        except Exception:
            pass
    p["is_running"] = is_running
    return ProjectInfo(**p)


@app.get("/api/projects", response_model=List[ProjectInfo])
def get_projects():
    projects = load_projects()
    try:
        compose_cmd = get_compose_cmd()
    except RuntimeError:
        compose_cmd = None

    with ThreadPoolExecutor(max_workers=min(8, max(1, len(projects)))) as executor:
        return list(executor.map(lambda p: _check_project_status(p, compose_cmd), projects))


@app.post("/api/projects/{project_id}/start")
def start_project(project_id: str):
    projects = load_projects()
    project = next((p for p in projects if p["id"] == project_id), None)

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    proj_dir = os.path.abspath(os.path.join(BASE_DIR, project["directory"]))
    if not os.path.exists(proj_dir):
        raise HTTPException(status_code=500, detail=f"Project directory not found: {proj_dir}")

    try:
        compose_cmd = get_compose_cmd()
        subprocess.run(
            compose_cmd + ["up", "--build", "-d"],
            cwd=proj_dir,
            check=True,
            capture_output=True,
            text=True,
            timeout=300,
        )
        return {"status": "success", "message": f"Started project {project['title']}"}
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=e.stderr or e.stdout or str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/projects/{project_id}/stop")
def stop_project(project_id: str):
    projects = load_projects()
    project = next((p for p in projects if p["id"] == project_id), None)

    if not project:
        raise HTTPException(status_code=404, detail="Project not found")

    proj_dir = os.path.abspath(os.path.join(BASE_DIR, project["directory"]))
    if not os.path.exists(proj_dir):
        raise HTTPException(status_code=500, detail=f"Project directory not found: {proj_dir}")

    try:
        compose_cmd = get_compose_cmd()
        subprocess.run(
            compose_cmd + ["down"],
            cwd=proj_dir,
            check=True,
            capture_output=True,
            text=True,
            timeout=120,
        )
        return {"status": "success", "message": f"Stopped project {project['title']}"}
    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=e.stderr or e.stdout or str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8080, reload=True)
