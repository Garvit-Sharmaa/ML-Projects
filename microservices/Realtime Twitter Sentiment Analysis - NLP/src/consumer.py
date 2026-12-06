import os
import json
import time
from confluent_kafka import Consumer, Producer, KafkaException, KafkaError
from flair.models import TextClassifier
from flair.data import Sentence
from utils import preprocess_text

KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
IN_TOPIC = "raw_tweets"
OUT_TOPIC = "processed_sentiments"
GROUP_ID = "sentiment-inference-group"

def main():
    print("Loading Flair Sentiment Model...")
    classifier = TextClassifier.load('en-sentiment')
    
    # Initialize Kafka Consumer
    consumer_conf = {
        'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS,
        'group.id': GROUP_ID,
        'auto.offset.reset': 'earliest'
    }
    consumer = Consumer(consumer_conf)
    consumer.subscribe([IN_TOPIC])

    # Initialize Kafka Producer (for sending results downstream if needed)
    producer_conf = {'bootstrap.servers': KAFKA_BOOTSTRAP_SERVERS}
    producer = Producer(producer_conf)

    print("Started Consumer/Inference Engine. Waiting for tweets...")

    try:
        while True:
            msg = consumer.poll(timeout=1.0)
            if msg is None:
                continue
            if msg.error():
                if msg.error().code() == KafkaError._PARTITION_EOF:
                    continue
                elif msg.error().code() == KafkaError.UNKNOWN_TOPIC_OR_PART:
                    print(f"Topic '{IN_TOPIC}' not ready yet. Retrying...")
                    time.sleep(2)
                    continue
                else:
                    raise KafkaException(msg.error())
            
            try:
                # Parse tweet
                tweet_data = json.loads(msg.value().decode('utf-8'))
                original_text = tweet_data.get('text', '')
                
                # Preprocess and Infer
                clean_text = preprocess_text(original_text)
                if not clean_text:
                    continue
                    
                sentence = Sentence(clean_text)
                classifier.predict(sentence)
                
                if len(sentence.labels) > 0:
                    sentiment = sentence.labels[0].value
                    score = sentence.labels[0].score
                    
                    print(f"[{sentiment}] (Score: {score:.4f}) -> {original_text[:100]}...")
                    
                    # Optional: push result to output topic
                    out_data = {
                        "id": tweet_data.get('id'),
                        "original_text": original_text,
                        "sentiment": sentiment,
                        "score": score
                    }
                    producer.produce(OUT_TOPIC, json.dumps(out_data).encode('utf-8'))
                    producer.poll(0)
                    
            except Exception as e:
                print(f"Error processing message: {e}")
                
    except KeyboardInterrupt:
        pass
    finally:
        producer.flush()
        consumer.close()

if __name__ == "__main__":
    main()
