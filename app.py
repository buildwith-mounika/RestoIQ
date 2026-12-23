
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# LOAD MODEL AND DATASET
# ==========================================

model = joblib.load("best_restaurant_model.pkl")
df = pd.read_csv("cleaned_restaurants.csv")

# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="resTOIQ",
    page_icon="🍽️",
    layout="wide"
)

def load_css():
    with open("style.css", encoding="utf-8") as f:
        st.markdown(
            f"<style>{f.read()}</style>", 
            unsafe_allow_html=True)

load_css()



# ==========================================
# SESSION STATE
# ==========================================

if "history" not in st.session_state:
    st.session_state.history = []

if "page" not in st.session_state:
    st.session_state.page = "Home"


# ==========================================
# NAVIGATION CALLBACKS
# ==========================================

def go_to_predict():
    st.session_state.page = "Predict Rating"

def go_to_explore():
    st.session_state.page = "Explore Restaurants"


# ==========================================
# TOP NAVIGATION
# ==========================================

logo_col, nav_col = st.columns([1, 3])

with logo_col:
    st.markdown(
        """
        <div style="display:flex; align-items:center; gap:12px;">
            <div style="
                width:45px;
                height:45px;
                border-radius:13px;
                background:linear-gradient(135deg,#9B7BD3,#6D8FD0);
                display:flex;
                align-items:center;
                justify-content:center;
                color:white; 
                font-size:28px;
                font-weight:900;
                font-family:Poppins,sans-serif;
            ">R</div>
            <span style="
                font-size:27px;
                font-weight:900;
                color:#60438E;
                font-family:Poppins,sans-serif;
            ">RestoIQ</span>
        </div>
        """,
        unsafe_allow_html=True
    )

with nav_col:
    page = st.radio(
        "Navigation",
        [
            "Home",
            "Predict Rating",
            "Explore Restaurants",
            "City Insights",
            "History"
        ],
        horizontal=True,
        label_visibility="collapsed",
        key="page"
    )

st.divider()


# ==========================================
# HOME PAGE
# ==========================================

if page == "Home":

    st.markdown("""
    <div class="hero">
        <h1>Discover. Predict. Dine Better.</h1>
        <p>
        Explore restaurants, understand dining trends and predict
        restaurant ratings with Machine Learning.
        </p>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Total Restaurants",
            f"{len(df):,}"
        )

    with col2:
        st.metric(
            "Average Rating",
            f"{df['Dining_Rating'].mean():.2f} ⭐"
        )

    with col3:
        st.metric(
            "Cities Available",
            df["City"].nunique()
        )

    st.markdown(
        '<div class="section-heading">Explore resTOIQ</div>',
        unsafe_allow_html=True
    )

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.subheader("⭐ Rating Prediction")
            st.write(
                "Predict restaurant ratings with our Random Forest model."
            )
            if st.button("Predict Rating", key="home_predict"):
                st.session_state.page = "Predict Rating"
                st.rerun()

    with c2:
        with st.container(border=True):
            st.subheader("🍴 Explore Restaurants")
            st.write(
                "Discover highly rated restaurants in Bangalore and Pune."
            )
            if st.button("Explore Now", key="home_explore"):
                st.session_state.page = "Explore Restaurants"
                st.rerun()

    st.markdown(
        '<div class="section-heading">City Overview</div>',
        unsafe_allow_html=True
    )

    summary = df.groupby("City").agg(
        Restaurants=("Restaurant_Name", "count"),
        Average_Rating=("Dining_Rating", "mean"),
        Average_Price=("Pricing_for_2", "mean")
    ).round(2)

    st.dataframe(
        summary,
        use_container_width=True
    )

    st.markdown(
        '<div class="section-heading">Restaurant Rating Distribution</div>',
        unsafe_allow_html=True
    )

    st.bar_chart(
        df["Dining_Rating"].value_counts().sort_index()
    )

# ==========================================
# RATING PREDICTION
# ==========================================

elif page == "Predict Rating":

    st.title("⭐ Predict Restaurant Rating")

    st.write(
        "Enter restaurant details to estimate its dining rating."
    )

    st.divider()

    city = st.selectbox(
        "Select City",
        ["Bangalore", "Pune"]
    )

    categories = sorted(
        df[df["City"] == city]["Category"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    category = st.selectbox(
        "Restaurant Category",
        categories
    )

    locality = st.text_input(
        "Restaurant Locality",
        placeholder="Example: Baner or Indiranagar"
    )

    col1, col2 = st.columns(2)

    with col1:
        price = st.number_input(
            "Price for Two (₹)",
            min_value=0,
            max_value=10000,
            value=500,
            step=50
        )

    with col2:
        reviews = st.number_input(
            "Number of Dining Reviews",
            min_value=0,
            max_value=100000,
            value=100,
            step=10
        )

    st.write("")

    if st.button("✨ Predict Dining Rating"):

        if not locality.strip():

            st.warning("Please enter restaurant locality.")

        else:

            input_data = pd.DataFrame({
                "City": [city],
                "Category": [category],
                "Locality": [locality.strip()],
                "Pricing_for_2": [price],
                "Dining_Review_Count": [reviews]
            })

            prediction = model.predict(input_data)[0]
            prediction = max(0, min(5, prediction))

            st.success("Rating prediction completed!")

            st.markdown(
                '<div class="section-heading">Your Prediction Result</div>',
                unsafe_allow_html=True
            )

            st.metric(
                "Estimated Dining Rating",
                f"{prediction:.2f} / 5 ⭐"
            )

            st.progress(prediction / 5)

            if prediction >= 4:
                st.success("Excellent predicted rating!")

            elif prediction >= 3:
                st.info("Good predicted rating!")

            else:
                st.warning("Average predicted rating.")

            st.caption(
                "This is a machine learning estimate, not an actual restaurant rating."
            )

            st.session_state.history.append({
                "City": city,
                "Category": category,
                "Locality": locality,
                "Price for Two": price,
                "Review Count": reviews,
                "Predicted Rating": round(prediction, 2)
            })

# ==========================================
# RESTAURANT DISCOVERY
# ==========================================

elif page == "Explore Restaurants":

    st.title("🍴 Discover Restaurants")

    st.write(
        "Explore highly rated restaurants available in our dataset."
    )

    col1, col2 = st.columns(2)

    with col1:
        city = st.selectbox(
            "Choose City",
            ["Bangalore", "Pune"],
            key="explore_city"
        )

    city_data = df[df["City"] == city].copy()

    with col2:
        category_list = sorted(
            city_data["Category"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        category = st.selectbox(
            "Choose Category",
            ["All Categories"] + category_list
        )

    locality = st.text_input(
        "Search Locality",
        placeholder="Enter locality name (optional)"
    )

    if st.button("🔍 Find Restaurants"):

        results = city_data.copy()

        if category != "All Categories":
            results = results[
                results["Category"] == category
            ]

        if locality.strip():
            results = results[
                results["Locality"]
                .astype(str)
                .str.contains(
                    locality.strip(),
                    case=False,
                    na=False,
                    regex=False
                )
            ]

        results = results.sort_values(
            by=["Dining_Rating", "Dining_Review_Count"],
            ascending=[False, False]
        ).head(10)

        if results.empty:

            st.warning("No matching restaurants found.")

        else:

            st.success(
                f"{len(results)} matching restaurants found!"
            )

            for _, restaurant in results.iterrows():

                with st.container(border=True):

                    st.subheader(
                        str(restaurant["Restaurant_Name"])
                    )

                    a, b, c = st.columns(3)

                    a.metric(
                        "Rating",
                        f"{restaurant['Dining_Rating']:.2f} ⭐"
                    )

                    b.metric(
                        "Price for Two",
                        f"₹{restaurant['Pricing_for_2']:.0f}"
                    )

                    c.metric(
                        "Dining Reviews",
                        int(restaurant["Dining_Review_Count"])
                    )

                    st.caption(
                        f"📍 {restaurant['Locality']} | "
                        f"{restaurant['Category']} | {restaurant['City']}"
                    )

# ==========================================
# CITY INSIGHTS
# ==========================================

elif page == "City Insights":

    st.title("📊 City-wise Restaurant Insights")

    summary = df.groupby("City").agg(
        Average_Rating=("Dining_Rating", "mean"),
        Average_Price=("Pricing_for_2", "mean"),
        Total_Restaurants=("Restaurant_Name", "count")
    ).round(2)

    st.subheader("Average Restaurant Rating")

    st.bar_chart(
        summary["Average_Rating"]
    )

    st.subheader("Average Price for Two")

    st.bar_chart(
        summary["Average_Price"]
    )

    st.subheader("Detailed City Statistics")

    st.dataframe(
        summary,
        use_container_width=True
    )

# ==========================================
# PREDICTION HISTORY
# ==========================================

elif page == "History":

    st.title("📜 Prediction History")

    if st.session_state.history:

        history_df = pd.DataFrame(
            st.session_state.history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv_file = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "⬇️ Download History CSV",
            data=csv_file,
            file_name="resTOIQ_prediction_history.csv",
            mime="text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.history = []
            st.rerun()

    else:

        st.info(
            "No prediction history yet. Make a prediction to see it here."
        )

# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    "<center style='color:#78877d;'>"
    "resTOIQ | Restaurant Intelligence System<br>"
    "Built with Python, Pandas, Scikit-learn and Streamlit"
    "</center>",
    unsafe_allow_html=True
)

