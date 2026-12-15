"""Stage 2+ web application launcher."""

import uvicorn

if __name__ == "__main__":
    uvicorn.run("app.web.app:app", host="127.0.0.1", port=8000, reload=False)
