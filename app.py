import streamlit as st
import pickle
import re
import tweepy
import time
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
import nltk

# ------------------------------------------------------------
# STEP 1: Insert your Bearer Token here 👇
BEARER_TOKEN = "AAAAAAAAAAAAAAAAAAAAACFB4wEAAAAA9tf6AW1dy%2B6qR5nv481hv7nwhPs%3D28HE0UURfdPSJK8MJOw4MuhgoF3xQz0selRKLianBjEzhJkPmB"
# ------------------------------------------------------------

# STEP 2: Initialize Tweepy client
def init_twitter_client():
    client = tweepy.Client(bearer_token=BEARER_TOKEN, wait_on_rate_limit=False)
    return client

# STEP 3: Load stopwords once
@st.cache_resource
def load_stopwords():
    nltk.download('stopwords')
    return stopwords.words('english')

# STEP 4: Load trained model and vectorizer
@st.cache_resource
def load_model_and_vectorizer():
    with open('model.pkl', 'rb') as model_file:
        model = pickle.load(model_file)
    with open('vectorizer.pkl', 'rb') as vectorizer_file:
        vectorizer = pickle.load(vectorizer_file)
    return model, vectorizer

# STEP 5: Preprocessing + sentiment prediction
def predict_sentiment(text, model, vectorizer, stop_words):
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stop_words]
    text = ' '.join(text)
    text = [text]
    text = vectorizer.transform(text)
    sentiment = model.predict(text)
    return "Negative" if sentiment == 0 else "Positive"

# Helper: Convert reset timestamp to human-readable
def human_time(unix_timestamp):
    try:
        return time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(int(unix_timestamp)))
    except:
        return "Unknown"

# STEP 6: Fetch latest tweets (cached for 3 minutes)
@st.cache_data(ttl=180)  # ⏳ Cache for 180 seconds (3 minutes)
def fetch_latest_tweets(username, count=5):
    client = init_twitter_client()
    sidebar_info = {}

    try:
        # --- Call 1: Get user ID by username ---
        user_response = client.get_user(username=username)
        user_id = user_response.data.id

        # Extract rate-limit info for username lookup
        if hasattr(user_response, "_response"):
            headers = user_response._response.headers
            sidebar_info["/2/users/by/username"] = {
                "remaining": headers.get("x-rate-limit-remaining", "N/A"),
                "reset": human_time(headers.get("x-rate-limit-reset"))
            }

        # --- Call 2: Fetch tweets ---
        tweets_response = client.get_users_tweets(
            id=user_id,
            max_results=count,
            tweet_fields=['created_at', 'text', 'lang']
        )

        # Extract rate-limit info for tweets endpoint
        if hasattr(tweets_response, "_response"):
            headers = tweets_response._response.headers
            sidebar_info["/2/users/:id/tweets"] = {
                "remaining": headers.get("x-rate-limit-remaining", "N/A"),
                "reset": human_time(headers.get("x-rate-limit-reset"))
            }

        return tweets_response, sidebar_info

    except tweepy.TooManyRequests:
        st.error("❌ Rate limit reached. Please wait 15 minutes and try again.")
        return None, None
    except Exception as e:
        st.error(f"Error fetching tweets: {e}")
        return None, None

# STEP 7: Create colored card for sentiment
def create_card(tweet_text, sentiment):
    color = "green" if sentiment == "Positive" else "red"
    card_html = f"""
    <div style="background-color: {color}; padding: 10px; border-radius: 5px; margin: 10px 0;">
        <h5 style="color: white;">{sentiment} Sentiment</h5>
        <p style="color: white;">{tweet_text}</p>
    </div>
    """
    return card_html

# STEP 8: Streamlit app
def main():
    st.title("🐦 Twitter Sentiment Analysis (Tweepy Version)")

    stop_words = load_stopwords()
    model, vectorizer = load_model_and_vectorizer()

    option = st.selectbox("Choose an option", ["Input text", "Get tweets from user"])

    if option == "Input text":
        text_input = st.text_area("Enter text to analyze sentiment")
        if st.button("Analyze"):
            if text_input.strip():
                sentiment = predict_sentiment(text_input, model, vectorizer, stop_words)
                st.success(f"Sentiment: {sentiment}")
            else:
                st.warning("Please enter some text!")

    elif option == "Get tweets from user":
        username = st.text_input("Enter Twitter username (without @)")
        if st.button("Fetch Tweets"):
            if username.strip():
                tweets, sidebar_info = fetch_latest_tweets(username)
                if tweets and tweets.data:
                    # Show rate-limit info in sidebar
                    if sidebar_info:
                        st.sidebar.subheader("📊 Twitter API Rate Limit Info")
                        for endpoint, data in sidebar_info.items():
                            st.sidebar.write(f"**{endpoint}**")
                            st.sidebar.write(f"- Remaining: {data['remaining']}")
                            st.sidebar.write(f"- Resets at: {data['reset']}")
                            if data["remaining"] != "N/A" and str(data["remaining"]).isdigit() and int(data["remaining"]) <= 2:
                                st.sidebar.warning(f"⚠️ Almost out of limit for {endpoint}")
                            st.sidebar.write("---")

                    # Show tweets and sentiments
                    for tweet in tweets.data:
                        tweet_text = tweet.text
                        sentiment = predict_sentiment(tweet_text, model, vectorizer, stop_words)
                        card_html = create_card(tweet_text, sentiment)
                        st.markdown(card_html, unsafe_allow_html=True)
                else:
                    st.warning("No tweets found or unable to fetch tweets.")
            else:
                st.warning("Please enter a username!")

if __name__ == "__main__":
    main()
