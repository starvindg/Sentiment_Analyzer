# Uvicorn is the web server that runs our FastAPI application.
import uvicorn


def main():
    """Start the API server on port 8000."""

    # "api:app" means:
    #   1. Import the file api.py.
    #   2. Find the FastAPI object named app inside it.
    # 0.0.0.0 allows the server to accept connections from outside this
    # computer too, which is useful if the project is later run in Docker.
    uvicorn.run("api:app", host="0.0.0.0", port=8000)


# Python sets __name__ to "__main__" when this file is run directly with
# `python main.py`. This prevents the server from starting if another file
# merely imports main.py.
if __name__ == "__main__":
    main()
