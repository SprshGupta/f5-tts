import os
import torch
import random
file_path = "../data/Hien_char/vocab.txt"  # Replace with the actual path
    
# with open(file_path, "r", encoding="utf-8") as f:
#     vocab_char_map = {}
#     for i, char in enumerate(f):
#         vocab_char_map[char[:-1]] = i
        
# vocab_size_total = len(vocab_char_map)    

# print(f"vocab_size_total: {vocab_size_total}")
invisible_chars = [
        '\u200b',  # Zero-width space
        '\u200c',  # Zero-width non-joiner
        '\u200d',  # Zero-width joiner
        '\u200e',  # Left-to-right mark
        '\u200f',  # Right-to-left mark
        '\uFEFF',  # Byte Order Mark (BOM)
        '\u2060',  # Invisible Separator
        '\u2063',  # Invisible No-break Space
        '\u0009',  # Horizontal Tab
        '\u000A',  # Line Feed
        '\u000D',  # Carriage Return
        # Add any other control characters you want to exclude
    ]

# Update vocab creation to exclude these invisible characters
with open(file_path, "r", encoding="utf-8") as f:
    vocab_char_map1 = {}
    for i, char in enumerate(f):
        char = char[:-1]  # Remove newline character

        # Skip the invisible characters
        if char in invisible_chars:
            continue

        # Add character to vocab_char_map
        vocab_char_map1[char] = i
# Make sure space is indexed as 0
assert vocab_char_map1[" "] == 0, "make sure space is of idx 0 in vocab.txt, cuz 0 is used for unknown char" 
# Reassign index values to ensure they are in range 1 to vocab_size - 1
unique_chars = list(vocab_char_map1.keys())
vocab_char_map = {}
new_index = 1

for char in unique_chars:
    if char != " ":
        vocab_char_map[char] = new_index
        new_index += 1

# Add space character back with index 0
vocab_char_map[" "] = 0
assert vocab_char_map[" "] == 0, "make sure space is of idx 0 in vocab.txt, cuz 0 is used for unknown char" 

# Calculate the new vocab size
vocab_size = len(vocab_char_map)

# Check for invalid indexes
invalid_indexes = [char for char, idx in vocab_char_map.items() if idx < 0 or idx >= vocab_size]
if invalid_indexes:
    print(f"Invalid indexes found for characters: {invalid_indexes}")


# Check if there are any duplicate characters
unique_chars = set(vocab_char_map.keys())
if len(unique_chars) < len(vocab_char_map):
    print("Duplicate characters found!")

print(vocab_size)    
print(vocab_char_map)