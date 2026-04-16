import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from Logger import Logger

logger = Logger()
csv_clean = "airbnb_clean.csv"

st.set_page_config(
    page_title="AirBnB Thessaloniki – 246 - Team B",
    layout="wide",
    initial_sidebar_state="expanded",
)

@st.cache_data
def load_data():
    try:
        return pd.read_csv(csv_clean)
    except FileNotFoundError:
        st.warning(f"'{csv_clean}' not found. Using sample data.")

def sidebar_filters(df):
    st.sidebar.title("Filters")
 
    regions = ["All"] + sorted(df["region"].dropna().unique().tolist())
    sel_region = st.sidebar.selectbox("Region", regions)
 
    price_min = float(df["price"].min()) if "price" in df else 0
    price_max = float(df["price"].max()) if "price" in df else 500
    sel_price = st.sidebar.slider(
        "Price per night (€)",
        min_value=price_min,
        max_value=price_max,
        value=(price_min, price_max),
        step=5.0,
    )
 
    sel_superhost = st.sidebar.checkbox("Superhosts only", value=False)
    sel_fav       = st.sidebar.checkbox("Guest favourites only", value=False)
 
    # Apply filters
    mask = pd.Series([True] * len(df))
    if sel_region != "All":
        mask &= df["region"] == sel_region
    if "price" in df.columns:
        mask &= df["price"].between(*sel_price)
    if sel_superhost and "superhost" in df.columns:
        mask &= df["superhost"] == 1
    if sel_fav and "guest_favourite" in df.columns:
        mask &= df["guest_favourite"] == 1
 
    return df[mask].reset_index(drop=True)

def page_overview(df):
    st.title("AirBnb Dashboard - Overview")
    st.markdown("**246 - Team B**")
    st.sidebar.markdown("---")

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Listings", len(df))
    c2.metric("Avg. Price (€)", f"{df['price'].mean():.2f}" if "price" in df else "N/A")
    c3.metric("Avg. Rating", f"{df['rating'].mean():.2f}" if "rating" in df else "N/A")
    c4.metric("Superhosts", f"{df['superhost'].sum()}" if "superhost" in df else "N/A")
    c5.metric("Guest Favourites", f"{df['guest_favourite'].sum()}" if "guest_favourite" in df else "N/A")

    col1, col2 = st.columns(2)
    with col1:
        if "region" in df.columns and "price" in df.columns:
            fig = px.box(
                df, x="region", y="price", color="region",
                title="Price Distribution per Region",
                labels={"price": "Price (€/night)", "region": "Region"},
                color_discrete_sequence=px.colors.qualitative.Set2,
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "rating" in df.columns:
            fig = px.histogram(
                df, x="rating", nbins=20, color="region" if "region" in df.columns else None,
                title="Rating Distribution",
                labels ={"rating": "Rating"},
                color_discrete_sequence=px.colors.qualitative.Set2
                )
        st.plotly_chart(fig, use_container_width=True)

def property_price_correlation(df):
    st.header("Property Type vs Price Correlation")
    st.markdown(
        "We define *property type* using the combination of beds, baths, "
        "bedrooms, and guests. Below is a correlation matrix between these "
        "numeric features and price."
    )
    num_cols = [c for c in ["price", "guests", "beds", "bedrooms", "baths",
                             "superhost", "guest_favourite", "rating", "num_reviews"]
                if c in df.columns]
    corr = df[num_cols].corr()
 
    fig = go.Figure(data=go.Heatmap(
        z=corr.values,
        x=corr.columns.tolist(),
        y=corr.index.tolist(),
        colorscale="RdBu",
        zmid=0,
        text=np.round(corr.values, 2),
        texttemplate="%{text}",
        hoverongaps=False,
    ))
    fig.update_layout(title="Correlation Matrix", height=500)
    st.plotly_chart(fig, use_container_width=True)
 
    # Scatter: beds vs price
    if "beds" in df.columns and "price" in df.columns:
        fig2 = px.scatter(
            df, x="beds", y="price", color="region",
            trendline="ols", opacity=0.6,
            title="Beds vs Price",
            labels={"beds": "Number of Beds", "price": "Price (€/night)"},
        )
        st.plotly_chart(fig2, use_container_width=True)
 
 
def top_bottom_rated(df):
    st.header("Top-10 & Bottom-10 Rated Stays")
    st.markdown(
        "We compute a **weighted score** = `rating × log1p(num_reviews)` "
        "to reward listings that are both highly rated and well-reviewed."
    )
 
    df2 = df.copy()
    if "rating" in df2.columns and "num_reviews" in df2.columns:
        df2["weighted_score"] = (
            df2["rating"].fillna(0) * np.log1p(df2["num_reviews"].fillna(0))
        )
        df2 = df2.dropna(subset=["weighted_score"])
 
        top10 = df2.nlargest(10, "weighted_score")[
            ["url", "region", "price", "rating", "num_reviews", "weighted_score"]
        ].reset_index(drop=True)
        bot10 = df2.nsmallest(10, "weighted_score")[
            ["url", "region", "price", "rating", "num_reviews", "weighted_score"]
        ].reset_index(drop=True)
 
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Top-10")
            fig = px.bar(
                top10, x=top10.index, y="weighted_score",
                color="region", hover_data=["rating", "num_reviews", "price"],
                title="Top-10 Weighted Score",
                labels={"x": "Rank", "weighted_score": "Weighted Score"},
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(top10.drop(columns=["url"]), use_container_width=True)
 
        with c2:
            st.subheader("Bottom-10")
            fig = px.bar(
                bot10, x=bot10.index, y="weighted_score",
                color="region", hover_data=["rating", "num_reviews", "price"],
                title="Bottom-10 Weighted Score",
                labels={"x": "Rank", "weighted_score": "Weighted Score"},
                color_discrete_sequence=px.colors.qualitative.Pastel,
            )
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(bot10.drop(columns=["url"]), use_container_width=True)
    else:
        st.warning("Rating / review data not available.")
 
 
def characteristics(df):
    st.header("Most Common Characteristics & Correlation with Rating")
 
    if "characteristics" not in df.columns:
        st.warning("No characteristics data.")
        return
 
    all_chars = {}
    for row in df["characteristics"].dropna():
        for c in str(row).split("|"):
            c = c.strip()
            if c:
                all_chars[c] = all_chars.get(c, 0) + 1
 
    if not all_chars:
        st.warning("No characteristic data found.")
        return
 
    char_df = pd.DataFrame(
        sorted(all_chars.items(), key=lambda x: -x[1]),
        columns=["Characteristic", "Count"]
    )
    fig = px.bar(
        char_df.head(20), x="Count", y="Characteristic",
        orientation="h", title="Top-20 Most Common Characteristics",
        color="Count", color_continuous_scale="Reds",
    )
    fig.update_layout(yaxis={"autorange": "reversed"})
    st.plotly_chart(fig, use_container_width=True)
 
    # Correlation of each char with rating
    if "rating" in df.columns:
        corr_rows = []
        for char in char_df["Characteristic"].head(15):
            has_char = df["characteristics"].apply(
                lambda x: 1 if isinstance(x, str) and char in x else 0
            )
            corr_val = has_char.corr(df["rating"].fillna(df["rating"].mean()))
            corr_rows.append({"Characteristic": char, "Correlation with Rating": corr_val})
 
        corr_char_df = pd.DataFrame(corr_rows).sort_values("Correlation with Rating")
        fig2 = px.bar(
            corr_char_df, x="Correlation with Rating", y="Characteristic",
            orientation="h", title="Characteristic vs Rating Correlation",
            color="Correlation with Rating", color_continuous_scale="RdBu", color_continuous_midpoint=0,
        )
        fig2.update_layout(yaxis={"autorange": "reversed"})
        st.plotly_chart(fig2, use_container_width=True)
 
 
def general_stats(df):
    st.header("General Statistics per Location")
 
    if "region" not in df.columns:
        st.warning("No region data.")
        return
 
    stats = df.groupby("region").agg(
        count=("price", "count"),
        avg_price=("price", "mean"),
        median_price=("price", "median"),
        avg_rating=("rating", "mean"),
        avg_reviews=("num_reviews", "mean"),
        pct_superhost=("superhost", "mean"),
        pct_fav=("guest_favourite", "mean"),
    ).round(2).reset_index()
    stats["pct_superhost"] = (stats["pct_superhost"] * 100).round(1)
    stats["pct_fav"]        = (stats["pct_fav"] * 100).round(1)
 
    st.dataframe(stats, use_container_width=True)
 
    col1, col2 = st.columns(2)
    with col1:
        fig = px.bar(
            stats, x="region", y="avg_price", color="region",
            title="Average Price per Region",
            labels={"avg_price": "Avg Price (€/night)"},
            error_y=df.groupby("region")["price"].std().values,
        )
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        fig = px.bar(
            stats, x="region", y="avg_rating", color="region",
            title="Average Rating per Region",
            labels={"avg_rating": "Avg Rating"},
        )
        st.plotly_chart(fig, use_container_width=True)
 
    fig = px.bar(
        stats, x="region",
        y=["pct_superhost", "pct_fav"],
        barmode="group",
        title="Superhost % and Guest Favourite % per Region",
        labels={"value": "%", "variable": "Category"},
    )
    st.plotly_chart(fig, use_container_width=True)
 
 
def map_locations(df):
    st.header("Map of Properties per Location")
 
    map_df = df.dropna(subset=["latitude", "longitude"]).copy()
 
    if map_df.empty:
        st.warning("No coordinate data available.")
        return
 
    map_df["info"] = (
        "Region: " + map_df["region"].fillna("") + "<br>"
        "Price: €" + map_df["price"].fillna(0).astype(int).astype(str) + "/night<br>"
        "Rating: " + map_df["rating"].fillna(0).astype(str) + "<br>"
        "Reviews: " + map_df["num_reviews"].fillna(0).astype(int).astype(str)
    )
 
    fig = px.scatter_mapbox(
        map_df,
        lat="latitude",
        lon="longitude",
        color="region",
        size="price",
        hover_name="region",
        hover_data={"price": True, "rating": True, "num_reviews": True,
                    "latitude": False, "longitude": False},
        zoom=11,
        height=600,
        title="AirBnB Listings – Thessaloniki",
        color_discrete_sequence=px.colors.qualitative.Set1,
    )
    fig.update_layout(mapbox_style="open-street-map")
    fig.update_layout(margin={"r": 0, "t": 40, "l": 0, "b": 0})
    st.plotly_chart(fig, use_container_width=True)
 
    st.caption(f"Showing {len(map_df)} listings with valid coordinates.")
 
@st.cache_resource
def train_model(df: pd.DataFrame):
    feature_cols = ["guests", "beds", "bedrooms", "baths",
                    "superhost", "guest_favourite", "rating", "num_reviews"]
    # Add region as encoded feature
    le = LabelEncoder()
    df = df.copy()
    if "region" in df.columns:
        df["region_enc"] = le.fit_transform(df["region"].fillna("Unknown"))
        feature_cols.append("region_enc")
    else:
        le = None
 
    available = [c for c in feature_cols if c in df.columns]
    X = df[available]
    y = df["price"]
 
    mask = y.notna()
    X, y = X[mask], y[mask]
 
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )
 
    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("rf", RandomForestRegressor(n_estimators=200, random_state=42, n_jobs=-1)),
    ])
    model.fit(X_train, y_train)
 
    y_pred = model.predict(X_test)
    mae  = mean_absolute_error(y_test, y_pred)
    r2   = r2_score(y_test, y_pred)
 
    return model, le, available, mae, r2

def ml_estimator(df):
    st.header("ML Price Estimator")
    st.markdown(
        "A **Random Forest Regressor** trained on all listing features "
        "to predict the nightly price. Fill in the property details below."
    )
 
    model, le, feature_cols, mae, r2 = train_model(df)
 
    col1, col2 = st.columns([2, 1])
    with col2:
        st.subheader("Model Performance")
        st.metric("MAE", f"€{mae:.2f}")
        st.metric("R² Score", f"{r2:.3f}")
 
        # Feature importances
        rf = model.named_steps["rf"]
        imp_df = pd.DataFrame({
            "Feature":    feature_cols,
            "Importance": rf.feature_importances_,
        }).sort_values("Importance", ascending=True)
        fig = px.bar(
            imp_df, x="Importance", y="Feature",
            orientation="h", title="Feature Importances",
            color="Importance", color_continuous_scale="Blues",
        )
        st.plotly_chart(fig, use_container_width=True)
 
    with col1:
        st.subheader("Predict a New Listing")
 
        region_opts = sorted(df["region"].dropna().unique().tolist())
        sel_region  = st.selectbox("Region", region_opts)
        g_col, bd_col, br_col, bt_col = st.columns(4)
        guests   = g_col.number_input("Guests",   1, 16, 2)
        beds     = bd_col.number_input("Beds",    1, 16, 1)
        bedrooms = br_col.number_input("Bedrooms",1, 10, 1)
        baths    = bt_col.number_input("Baths",   1, 8,  1)
 
        s_col, f_col = st.columns(2)
        superhost = s_col.checkbox("Superhost")
        fav       = f_col.checkbox("Guest Favourite")
 
        rating     = st.slider("Expected Rating", 1.0, 5.0, 4.5, 0.1)
        num_reviews= st.slider("Number of Reviews", 0, 500, 50)
 
        if st.button("Estimate Price", use_container_width=True):
            row = {
                "guests":          guests,
                "beds":            beds,
                "bedrooms":        bedrooms,
                "baths":           baths,
                "superhost":       int(superhost),
                "guest_favourite": int(fav),
                "rating":          rating,
                "num_reviews":     num_reviews,
            }
            if le is not None and "region_enc" in feature_cols:
                try:
                    row["region_enc"] = le.transform([sel_region])[0]
                except Exception:
                    row["region_enc"] = 0
 
            input_df = pd.DataFrame([{c: row.get(c, 0) for c in feature_cols}])
            pred = model.predict(input_df)[0]
 
            st.success(f"### Estimated price: **€{pred:.0f} / night**")
            st.markdown(
                f"*Based on a Random Forest model (MAE ≈ €{mae:.1f}, R² ≈ {r2:.2f})*"
            )


def main():
    df  = load_data()
    df = sidebar_filters(df)

    pages = {
        "Overview": page_overview,
        "Property-Price Correlation": property_price_correlation,
        "Top/Bottom Rated": top_bottom_rated,
        # "Characteristics": characteristics,
        "General Stats": general_stats,
        "Map": map_locations,
        "ML Price Estimator": ml_estimator
        }

    st.sidebar.markdown("---")
    st.sidebar.subheader("Navigation")
    page_name = st.sidebar.radio("Go to", list(pages.keys()), label_visibility="collapsed")
    pages[page_name](df)
    
    st.sidebar.markdown("---")
    st.sidebar.caption(f"Showing **{len(df)}** of {len(load_data())} listings")

 
if __name__ == "__main__":
    main()