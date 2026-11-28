def load_characters(file_path, invisible_chars):
    """Loads characters from a file, ignoring specified invisible characters."""
    with open(file_path, 'r', encoding='utf-8') as f:
        chars = {line.strip() for line in f if line.strip() and line.strip() not in invisible_chars}
    return chars

def find_missing_characters(new_vocab_path, old_vocab_path):
    """Finds characters present in new_vocab but missing in old_vocab."""
    invisible_chars = {
        '\u200b', '\u200c', '\u200d', '\u200e', '\u200f',
        '\uFEFF', '\u2060', '\u2063', '\u0009', '\u000A', '\u000D'
    }
    
    new_chars = load_characters(new_vocab_path, invisible_chars)
    old_chars = load_characters(old_vocab_path, invisible_chars)
    
    missing_chars = new_chars - old_chars

    with open("./vocab.txt", 'w', encoding='utf-8') as f:
        for char in missing_chars:
            f.write(char + '\n')
    
    print(f"Total missing characters: {len(missing_chars)}")
    print(f"old char len:{len(old_chars)}")
    print(f"new char len:{len(new_chars)}")
    print("Missing characters:")
    for char in missing_chars:
        print(char)
    
    return missing_chars

# Example usage
old_vocab_path = "../data/sanyam_char/vocab.txt"  # Update with actual file path
new_vocab_path = "../data/HiEn_char/vocab.txt"  # Update with actual file path
find_missing_characters(new_vocab_path, old_vocab_path)
