from model import train_model, predict_news

print("=" * 50)
print("      AI Based Fake News Detection Tool")
print("=" * 50)

# Train Model
model, vectorizer = train_model()

print("\nModel trained successfully!")

while True:
    print("\n1. Detect News")
    print("2. Exit")

    choice = input("\nEnter your choice: ")

    if choice == "1":
        news = input("\nEnter News Text: ")
        predict_news(news, model, vectorizer)

    elif choice == "2":
        print("\nThank you for using the Fake News Detection Tool!")
        break

    else:
        print("\nInvalid choice! Please try again.")