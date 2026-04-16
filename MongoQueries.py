from pymongo import MongoClient
from Logger import Logger

logger = Logger()

def get_col():
    client = MongoClient("mongodb://eu:Gm8WQhwE@db.csd.auth.gr:27117/?authSource=admin")
    col = client["eu"]["teamb_246"]
    
    return col

def count_per_region(col):
    logger.info("Listing count per region")
    pipeline = [
        {"$group": {"_id": "$region", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
    ]
    for doc in col.aggregate(pipeline):
        logger.info(f"{doc['_id']}: {doc['count']} listings")

def avg_price_per_region(col):
    logger.info("Average price per night per region")
    pipeline = [
        {"$match": {"price_per_night": {"$ne": None, "$gt": 0}}},
        {"$group": {
            "_id": "$region",
            "avg_price": {"$avg": "$price_per_night"},
            "min_price": {"$min": "$price_per_night"},
            "max_price": {"$max": "$price_per_night"},
        }},
        {"$sort": {"avg_price": -1}},
    ]
    for doc in col.aggregate(pipeline):
        logger.info(f"{doc['_id']}: avg €{doc['avg_price']:.1f} "
                    f"(min €{doc['min_price']:.0f}, max €{doc['max_price']:.0f})")


def top_rated(col):
    logger.info("Top-5 highest-rated listings (≥10 reviews)")
    cursor = (
        col.find(
            {"review_score": {"$ne": None}, "review_count": {"$gte": 10}},
            {"url": 1, "region": 1, "review_score": 1, "review_count": 1, "price_per_night": 1, "_id": 0}
        )
        .sort("review_score", -1)
        .limit(5)
    )
    for i, doc in enumerate(cursor, 1):
        logger.info(f"{i}. Score {doc.get('review_score')} | "
              f"{doc.get('review_count')} reviews | "
              f"€{doc.get('price_per_night')} | "
              f"{doc.get('region')} | {doc.get('url')}")

def superhost_stats(col):
    logger.info("Superhost vs Non-superhost stats")
    pipeline = [
        {"$group": {
            "_id": "$superhost",
            "count": {"$sum": 1},
            "avg_price": {"$avg": "$price_per_night"},
            "avg_score": {"$avg": "$review_score"},
        }},
    ]
    for doc in col.aggregate(pipeline):
        label = "Superhost" if doc["_id"] else "Regular host"
        logger.info(f"{label}: {doc['count']} listings | "
                    f"avg €{(doc['avg_price'] or 0):.1f} | "
                    f"avg rating {(doc['avg_score'] or 0):.2f}")

def guest_favourite_stats(col):
    logger.info("Guest favourite listings")
    count = col.count_documents({"guest_favourite": True})
    total = col.count_documents({})
    logger.info(f"Guest favourites: {count}/{total} ({100*count/max(total,1):.1f}%)")

def characteristics_stats(col):
    logger.info("Most common characteristics")
    pipeline = [
        {"$unwind": "$characteristics"},
        {"$group": {"_id": "$characteristics", "count": {"$sum": 1}}},
        {"$sort": {"count": -1}},
        {"$limit": 10},
    ]
    for doc in col.aggregate(pipeline):
        logger.info(f"  {doc['_id']}: {doc['count']}")

def price_buckets(col):
    logger.info("Price distribution buckets")
    pipeline = [
        {"$match": {"price_per_night": {"$ne": None, "$gt": 0}}},
        {"$bucket": {
            "groupBy": "$price_per_night",
            "boundaries": [0, 30, 60, 100, 150, 200, 300, 10000],
            "default": "Other",
            "output": {"count": {"$sum": 1}},
        }},
    ]
    for doc in col.aggregate(pipeline):
        logger.info(f"€{doc['_id']}+: {doc['count']} listings")

def listings_with_coords(col):
    logger.info("Listings with valid coordinates")
    count = col.count_documents({
        "latitude": {"$ne": None},
        "longitude": {"$ne": None},
    })
    logger.info(f"{count} listings have lat/lon data")


if __name__ == "__main__":
    col = get_col()
    count_per_region(col)
    avg_price_per_region(col)
    top_rated(col)
    superhost_stats(col)
    guest_favourite_stats(col)
    characteristics_stats(col)
    price_buckets(col)
    listings_with_coords(col)