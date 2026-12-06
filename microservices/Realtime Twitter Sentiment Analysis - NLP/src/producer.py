import os
import json
import time
import tweepy
from confluent_kafka import Producer
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

BEARER_TOKEN = os.getenv("BEARER_TOKEN") or os.getenv("TWITTER_BEARER_TOKEN")
CONSUMER_KEY = os.getenv("CONSUMER_KEY")
CONSUMER_SECRET = os.getenv("CONSUMER_SECRET")
ACCESS_TOKEN = os.getenv("ACCESS_TOKEN")
ACCESS_TOKEN_SECRET = os.getenv("ACCESS_TOKEN_SECRET")
QUERY = os.getenv("TWITTER_QUERY", "#crypto")
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
TOPIC = "raw_tweets"

def delivery_report(err, msg):
    """ Called once for each message produced to indicate delivery result. """
    if err is not None:
        print(f'Message delivery failed: {err}')
    else:
        print(f'Message delivered to {msg.topic()} [{msg.partition()}]')

def main():
    if not BEARER_TOKEN or BEARER_TOKEN == "your_bearer_token":
        print("Please configure your Twitter API credentials in .env")
        return

    # Initialize Tweepy
    api = tweepy.Client(BEARER_TOKEN, CONSUMER_KEY, CONSUMER_SECRET, ACCESS_TOKEN, ACCESS_TOKEN_SECRET)
    
    # Initialize Kafka Producer
    conf = {'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS}
    producer = Producer(conf)
    
    print(f"Starting Twitter ingestion for query: {QUERY}")
    since_id = None

    try:
        while True:
            try:
                # Note: For production, Tweepy's StreamingClient is better for real-time.
                # We use search_recent_tweets here to mimic the original notebook logic.
                search_kwargs = {"query": QUERY, "max_results": 10}
                if since_id is not None:
                    search_kwargs["since_id"] = since_id
                response = api.search_recent_tweets(**search_kwargs)

                if response.data:
                    newest_id = max(int(tweet.id) for tweet in response.data)
                    since_id = max(since_id, newest_id) if since_id is not None else newest_id

                    for tweet in response.data:
                        data = {
                            "id": tweet.id,
                            "text": tweet.text,
                            "created_at": str(time.time())
                        }
                        producer.produce(TOPIC, json.dumps(data).encode('utf-8'), callback=delivery_report)

                    # Wait for any outstanding messages to be delivered
                    producer.poll(0)

                # Rate limit backoff
                time.sleep(10)

            except Exception as e:
                print(f"Error fetching tweets: {e}")
                time.sleep(30) # Backoff on error
    except KeyboardInterrupt:
        pass
    finally:
        producer.flush()

if __name__ == "__main__":
    main()
