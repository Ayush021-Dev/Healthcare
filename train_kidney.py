from collections import Counter

print("FULL DATASET DISTRIBUTION")
print(Counter(y))
print("Total samples:", len(y))

print("\nTRAIN SET DISTRIBUTION")
print(Counter(y_train))
print("Train samples:", len(y_train))
print("Train ratio:", len(y_train) / len(y))

print("\nTEST SET DISTRIBUTION")
print(Counter(y_test))
print("Test samples:", len(y_test))
print("Test ratio:", len(y_test) / len(y))
