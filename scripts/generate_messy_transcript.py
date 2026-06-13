import json
import random
import time

def generate_messy_transcript(filename="messy_stress_test.json", num_segments=600):
    speakers = ["Alice", "Bob", "Charlie", "David", "Eve", "Unknown Speaker"]
    
    # Messy components
    fillers = ["um", "uh", "like", "you know", "sort of", "kind of", "actually", "basically", "I mean", "literally"]
    interruptions = ["Wait, hang on", "Sorry to interrupt but", "Can you repeat that?", "I didn't catch that", "Who is this?", "Is my mic on?"]
    topics = [
        "Q4 server migration", 
        "Changing the coffee machine vendor", 
        "Kubernetes cluster resizing", 
        "The holiday party budget",
        " fixing the login bug on iOS",
        "Why the wifi is so slow"
    ]
    
    technical_jargon = [
        "microservices architecture", "latency spikes", "throughput bottleneck", "AWS Lambda cold starts", 
        "PostgreSQL indexing", "react native bridge", "concurrent connections", "garbage collection pauses"
    ]

    segments = []
    current_time = 1767860000000 # Arbitrary start timestamp
    
    print(f"Generating {num_segments} messy segments...")
    
    for i in range(num_segments):
        speaker = random.choice(speakers)
        
        # Decide if this is a messy segment or a content segment
        is_messy = random.random() < 0.6  # 60% chance of being messy/low value
        
        words = []
        
        if is_messy:
            # Generate pure chaos
            length = random.randint(3, 15)
            for _ in range(length):
                if random.random() < 0.5:
                    words.append(random.choice(fillers))
                else:
                    words.append(random.choice(["yeah", "okay", "right", "sure", "I guess"]))
            
            if random.random() < 0.2:
                words.append(random.choice(interruptions))
                
        else:
            # Generate somewhat meaningful but cluttered content
            topic = random.choice(topics)
            jargon = random.choice(technical_jargon)
            
            # Start with fillers
            words.extend([random.choice(fillers) for _ in range(random.randint(1, 3))])
            
            # Core message
            words.append(f"we need to talk about the {topic}")
            words.append(random.choice(fillers))
            words.append(f"because the {jargon} is just")
            words.append(random.choice(["terrible", "bad", "not working", "failing"]))
            
            # End with repetition
            words.append("you know?")
            words.append("it's just " + random.choice(["terrible", "bad"]))
        
        text = " ".join(words)
        
        segments.append({
            "speaker": speaker,
            "text": text,
            "timestamp": current_time
        })
        
        # Increment time randomly
        current_time += random.randint(1000, 5000)

    # Wrap in expected structure
    # Some users might upload a list, others a dict with 'transcript', let's stick to the list format the pipeline typically expects or handle both.
    # The pipeline seems to handle lists directly based on previous files.
    
    with open(filename, "w") as f:
        json.dump(segments, f, indent=2)
    
    print(f"Successfully generated {filename} with size {len(segments)} segments.")

if __name__ == "__main__":
    generate_messy_transcript()
