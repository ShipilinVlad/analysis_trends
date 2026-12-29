import os


def main() -> None:
    import uvicorn

    uvicorn.run(
        "youtube_analytics.api:create_app",
        factory=True,
        host=os.environ.get("YOUTUBE_ANALYTICS_API_HOST", "127.0.0.1"),
        port=int(os.environ.get("YOUTUBE_ANALYTICS_API_PORT", "8000")),
        proxy_headers=True,
    )


if __name__ == "__main__":
    main()
