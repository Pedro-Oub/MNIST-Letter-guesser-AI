import pygame
import sys
import tensorflow as tf
import numpy as np
from PIL import Image, ImageOps, ImageFilter
import matplotlib.pyplot as plt

'''LOGIC IMPLEMNTATION'''

class Board():
    # Initialise the boaard with set dimensions passed as a tuple
    def __init__(self, dimensions):
        self.board = []
        self.length = dimensions[0]
        self.width = dimensions[1]
        for _ in range(self.length):
            row = []
            for _ in range(self.width):
                row.append(0)
            self.board.append(row)

    def get_board(self):
        return self.board
    
    def print_board(self):
        print (self.board)

    def reset_board(self):
        for row in range(len(self.board)):
            for col in range(len(self.board[row])):
                self.board[row][col] = 0


'''INTERFACE IMPLEMENTATION'''
# Colors
BLACK = (0, 0, 0)
LIGHT_GREY = (200, 200, 200)
GREY = (110, 110, 110)
DARK_GREY = (50, 50, 50)
WHITE = (255, 255, 255)
RED = (255, 200, 200)
MAROON = (150, 0, 0)
DARK_RED = (200, 0, 0)


# Window size
WINDOW_WIDTH = 560
WINDOW_HEIGHT = 560

# Creation and update of the game grid
def draw_blocks(board):
    block_size = int(WINDOW_WIDTH / board.length)
    for y in range(board.length):
        for x in range(board.width):
            block = pygame.Rect(x * block_size, y * block_size, block_size, block_size)
            value = board.board[y][x]
            gray = 255 - int(value * 255)
            color = (gray, gray, gray)
            pygame.draw.rect(screen, color, block)

def draw_grid(board):
    block_size = int(WINDOW_WIDTH/board.length)
    for x in range(0, WINDOW_WIDTH, block_size):
        for y in range(0, WINDOW_HEIGHT, block_size):
            block = pygame.Rect(x, y, block_size, block_size)
            pygame.draw.rect(screen, BLACK, block, 1)


def paint(board, brush_size=2):
    pos = pygame.mouse.get_pos()
    grid_x = int(pos[0] / (WINDOW_WIDTH / board.length))
    grid_y = int(pos[1] / (WINDOW_HEIGHT / board.length))
    
    for dy in range(-brush_size, brush_size + 1):
        for dx in range(-brush_size, brush_size + 1):
            x = grid_x + dx
            y = grid_y + dy
            if 0 <= x < board.width and 0 <= y < board.length:
                dist = (dx**2 + dy**2) ** 0.5
                if dist <= brush_size:
                    intensity = max(0, 1 - (dist / brush_size))
                    board.board[y][x] = min(1.0, board.board[y][x] + intensity * 0.7)

def show_image(image):
    # What the model sees 
    if show_image:
        plt.imshow(image, cmap="gray")
        plt.title("Model Input (28x28 centered)")
        plt.axis("off")
        plt.show()                
    
# Main display definition, all display related functions are called here
def display():
    global screen, clock
    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    clock = pygame.time.Clock()
    screen.fill(WHITE)
    game_board = Board((56, 56))

    while True:
        draw_blocks(game_board)
        draw_grid(game_board)
        events = pygame.event.get()
        for event in events:
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                paint(game_board)
            elif event.type == pygame.MOUSEMOTION:
                if pygame.mouse.get_pressed()[0]:
                    paint(game_board)
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    guess_num(game_board)
                elif event.key == pygame.K_RSHIFT:
                    show_image(guess_num(game_board))
                elif event.key == pygame.K_BACKSPACE:
                    game_board.reset_board()

        pygame.display.update()


'''AI IMPLEMENTATION'''

if len(sys.argv) != 3:
    raise ValueError("Usage: 'program file' 'model' 'mode'") #Modes are import or save
if sys.argv[2] == "save":
# Train and save AI into file

# Use MNIST handwriting dataset
    mnist = tf.keras.datasets.mnist

    # Prepare data for training
    (x_train, y_train), (x_test, y_test) = mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    y_train = tf.keras.utils.to_categorical(y_train)
    y_test = tf.keras.utils.to_categorical(y_test)
    x_train = x_train.reshape(
        x_train.shape[0], x_train.shape[1], x_train.shape[2], 1
    )
    x_test = x_test.reshape(
        x_test.shape[0], x_test.shape[1], x_test.shape[2], 1
    )

    # Create a convolutional neural network
    model = tf.keras.models.Sequential([

        # Convolutional layer. Learn 32 filters using a 3x3 kernel
        tf.keras.layers.Conv2D(
            32, (3, 3), activation="relu", input_shape=(28, 28, 1)
        ),

        # Max-pooling layer, using 2x2 pool size
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),

        # Flatten units
        tf.keras.layers.Flatten(),

        # Add a hidden layer with dropout
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.Dropout(0.5),

        # Add an output layer with output units for all 10 digits
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    # Train neural network
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )
    model.fit(x_train, y_train, epochs=10)

    # Evaluate neural network performance
    model.evaluate(x_test,  y_test, verbose=2)

    filename = sys.argv[1]
    model.save(filename)
    print(f"Model saved to {filename}.")

elif sys.argv[2] == "import":
    model = tf.keras.models.load_model(sys.argv[1])

else:
    raise ValueError("Mode error: save or import")

# Predict anumber drawn on the board using the model
def guess_num(game_board):

    # Convert board to grayscale image
    board = np.array(game_board.board, dtype=np.float32)
    img = Image.fromarray((board * 255).astype(np.uint8))

    # Apply a light Gaussian blur
    img = img.filter(ImageFilter.GaussianBlur(radius=1))

    # Resize first to avoid losing detail
    img = img.resize((28, 28), Image.Resampling.LANCZOS)

    # Get bounding box of the digit
    bbox = img.getbbox()
    if bbox:
        img = img.crop(bbox)

    # Paste cropped digit into a new blank 28x28 image (centered)
    new_img = Image.new("L", (28, 28), color=0)
    digit_w, digit_h = img.size
    offset = ((28 - digit_w) // 2, (28 - digit_h) // 2)
    new_img.paste(img, offset)

    # Normalize to [0, 1] and reshape
    img_arr = np.array(new_img, dtype=np.float32) / 255.0
    img_arr = img_arr.reshape(1, 28, 28, 1)

    # Run through model
    predictions = model.predict(img_arr)
    print(f"Prediction distribution: {predictions}")
    print(f"Predicted number: {np.argmax(predictions)}")

    return new_img

# Utility message
print(f"Mnist digit guesser:\nUsage:\nMouse 1 to draw\n\
ENTER to predict number\nBACKSPACE to errase\n\
RIGHT SHIFT to predict with mnist image")

display()

# Program by Pedro Oubiña S. 2025