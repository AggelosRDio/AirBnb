import re
import pandas as pd
import numpy as np
from pymongo import MongoClient
from Logger import Logger

logger = Logger()

def load_from_mongo():
    client = MongoClient("mongodb://eu:Gm8WQhwE@db.csd.auth.gr:27117/?authSource=admin")
    col = client["eu"]["teamb_246"]
    docs = list(col.find({}, {"_id": 0}))
    return pd.DataFrame(docs)

def clean_price(val):
    if pd.isna(val) or val is None:
        return np.nan
    s = str(val).replace(",", "").replace("€", "").replace("$", "").strip()
    nums = re.findall(r"\d+\.?\d*", s)
    return float(nums[0]) if nums else np.nan
 
def clean_numeric(val):
    if pd.isna(val) or val is None:
        return np.nan
    try:
        return float(val)
    except (ValueError, TypeError):
        nums = re.findall(r"\d+\.?\d*", str(val))
        return float(nums[0]) if nums else np.nan

def clean_bool(val):
    if isinstance(val, bool):
        return int(val)
    if isinstance(val, (int, float)):
        return int(bool(val))
    if isinstance(val, str):
        return 1 if val.lower() in ("true", "yes", "1") else 0
    return 0
 
KNOWN_CHARACTERISTICS = [
    "Self check-in",
    "Great location",
    "Superhost",
    "Free cancellation",
    "Wifi",
    "Kitchen",
    "Pool",
    "Parking",
    "Air conditioning",
    "Pets allowed",
]
 
def clean_characteristics(val):
    """Return a pipe-separated string of found characteristics."""
    if val is None:
        return ""
    if isinstance(val, list):
        cleaned = [c.strip() for c in val if isinstance(c, str) and c.strip()]
        return "|".join(cleaned)
    return str(val).strip()

def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    
    logger.info(f"  Raw shape: {df.shape}")
 
    # Drop duplicates
    df = df.drop_duplicates(subset="url", keep="first")
 
    # Rename columns for clarity
    rename_map = {
        "price_per_night": "price",
        "review_score":    "rating",
        "review_count":    "num_reviews",
    }
    df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
 
    # Clean numeric fields
    df["price"]       = df["price"].apply(clean_price)
    df["rating"]      = df["rating"].apply(clean_numeric)
    df["num_reviews"] = df["num_reviews"].apply(clean_numeric).astype("Int64")
    df["guests"]      = df["guests"].apply(clean_numeric).astype("Int64")
    df["beds"]        = df["beds"].apply(clean_numeric).astype("Int64")
    df["bedrooms"]    = df["bedrooms"].apply(clean_numeric).astype("Int64")
    df["baths"]       = df["baths"].apply(clean_numeric)
 
    # Clean boolean fields
    df["superhost"]        = df["superhost"].apply(clean_bool)
    df["guest_favourite"]  = df["guest_favourite"].apply(clean_bool)
 
    # Clean characteristics
    df["characteristics"] = df["characteristics"].apply(clean_characteristics)
 
    # Clean coordinates
    df["latitude"] = pd.to_numeric(df["latitude"],  errors="coerce")
    df["longitude"] = pd.to_numeric(df["longitude"], errors="coerce")
 
    # Sanity check: keep only Thessaloniki-area coords
    lat_ok = df["latitude"].between(40.0, 41.5)
    lon_ok = df["longitude"].between(22.5, 23.5)
    df.loc[~(lat_ok & lon_ok), ["latitude", "longitude"]] = np.nan
 
    # Remove extreme price outliers
    q_low = df["price"].quantile(0.01)
    q_high = df["price"].quantile(0.99)
    df = df[df["price"].between(q_low, q_high) | df["price"].isna()]
 
    # Rating sanity
    df.loc[~df["rating"].between(0, 5), "rating"] = np.nan
 
    # Drop rows with no price AND no rating
    df = df[~(df["price"].isna() & df["rating"].isna())]
 
    # Reset index
    df = df.reset_index(drop=True)
 
    # Final column order
    cols = [
        "url", "region", "price", "guests", "beds", "bedrooms", "baths",
        "superhost", "guest_favourite", "rating", "num_reviews",
        "host_name", "characteristics", "latitude", "longitude", "scraped_at"
    ]
    existing_cols = [c for c in cols if c in df.columns]
    df = df[existing_cols]
 
    logger.info(f"Cleaned shape: {df.shape}")
    logger.info(f"Regions: {df['region'].value_counts().to_dict()}")
    logger.info(f"Price range: €{df['price'].min():.0f} – €{df['price'].max():.0f}")
    logger.info(f"Avg rating: {df['rating'].mean():.2f}")
    return df

def begin_preprocessing():
    logger.info("Preprocessing data...")
    raw_df = load_from_mongo()
    clean_df = preprocess(raw_df)
    logger.info("Final DataFrame:")
    logger.info(clean_df.head())
    logger.info(clean_df.dtypes)
    clean_df.to_csv("airbnb_clean.csv", index=False)
    logger.info("Saved to airbnb_clean.csv")
    logger.info("Preprocessing completed.")

if __name__ == "__main__":
    begin_preprocessing()
