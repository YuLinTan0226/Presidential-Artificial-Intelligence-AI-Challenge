from bing_image_downloader import downloader

SEARCHES = {
    "good": [
        "fresh food",
        "fresh fruits",
        "fresh vegetables",
        "fresh cooked meal"
    ],
    "bad": [
        "spoiled food",
        "moldy food",
        "rotten food",
        "expired food"
    ]
}

for label, queries in SEARCHES.items():
    for q in queries:
        downloader.download(
            q,
            limit=200,
            output_dir="data/raw",
            adult_filter_off=True,
            force_replace=False,
            timeout=60
        )
