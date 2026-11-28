import os
import subprocess

# Constants
REPO_URL = "https://github.com/whilter-ai/charp.git"
PROTO_DIR = "charp/protos/src/main/protos/charp/"  # Adjust this path inside the cloned repo
OUTPUT_DIR = "F5-TTS/src/f5_tts/kafka_utils/proto-new/"  # Directory where generated Python files will go


# Step 1: Clone or pull latest changes from the GitHub repo
def update_proto_repo():
    if os.path.isdir("charp"):
        print("Updating existing repo...")
        subprocess.run(["git", "-C", "charp", "pull"], check=True)
        subprocess.run(["git", "-C", "charp", "checkout", "dev"], check=True)
    else:
        print("Cloning repo...")
        subprocess.run(["git", "clone", "-b", "dev", REPO_URL, "charp"], check=True)


# Step 2: Compile `.proto` files
def compile_protos():
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    for root, _, files in os.walk(PROTO_DIR):
        # Find all `.proto` files in current directory and subdirectories
        proto_files = [f for f in files if f.endswith(".proto")]

        for proto_file in proto_files:
            proto_path = os.path.join(root, proto_file)

            # Preserve subfolder structure in output directory
            relative_path = os.path.relpath(root, PROTO_DIR)
            output_path = os.path.join(OUTPUT_DIR, relative_path)
            os.makedirs(output_path, exist_ok=True)

            command = [
                "python3", "-m", "grpc_tools.protoc",
                f"-I={PROTO_DIR}",
                f"--python_out={OUTPUT_DIR}",
                f"--grpc_python_out={OUTPUT_DIR}",
                proto_path
            ]

            print(f"Compiling {proto_file} in {relative_path}...")
            subprocess.run(command, check=True)


# Run update and compile steps
if __name__ == "__main__":
    print("Starting proto update and compilation...")
    update_proto_repo()
    compile_protos()
    print("Proto files have been updated and compiled successfully.")
