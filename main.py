import pygame
import sys
import tensorflow as tf
import numpy as np
from PIL import Image, ImageFilter
import matplotlib.pyplot as plt

'''LOGIC IMPLEMNTATION'''

class Board():
    # Initialise the board with set dimensions passed as a tuple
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
RED = (155, 0, 0)
DARK_BLUE =  (0, 0, 100)
GREEN = (0, 155, 0)
YELLOW = (200, 200, 0)


# Window size
BOARD_SIZE = 560
SIDEBAR_SIZE = 300
WINDOW_WIDTH = BOARD_SIZE + SIDEBAR_SIZE
WINDOW_HEIGHT = BOARD_SIZE

# Creation and update of the game grid
def draw_blocks(board):
    block_size = int(BOARD_SIZE/ board.length)
    for y in range(board.length):
        for x in range(board.width):
            block = pygame.Rect(x * block_size, y * block_size, block_size, block_size)
            value = board.board[y][x]
            gray = 255 - int(value * 255)
            color = (gray, gray, gray)
            pygame.draw.rect(screen, color, block)

def draw_grid(board):
    block_size = int(BOARD_SIZE/board.length)
    for x in range(0, BOARD_SIZE, block_size):
        for y in range(0, BOARD_SIZE, block_size):
            block = pygame.Rect(x, y, block_size, block_size)
            pygame.draw.rect(screen, BLACK, block, 1)

# Creation of the informational sidebar
def draw_sidebar(predicted_digit, distribution):
    sidebar_rect = pygame.Rect(BOARD_SIZE, 0, SIDEBAR_SIZE, WINDOW_HEIGHT)
    pygame.draw.rect(screen, BLACK, sidebar_rect)

    padding = 20
    x = BOARD_SIZE + padding
    content_width = SIDEBAR_SIZE - padding * 2

    title_surface = title_font.render("DIGIT GUESSER", True, GREEN)
    screen.blit(title_surface, (x, 20)) 

    credits_text = "Project by Pedro-Oub 2026"
    credits_surface = label_font.render(credits_text, True, GREEN)
    screen.blit(credits_surface, (x-5, 540)) 

    pred_text = f"Predicted digit: {predicted_digit}   ({int(max(distribution)*100)}%)" if predicted_digit is not None else "Predicted digit: -"
    pred_surface = pred_font.render(pred_text, True, RED)
    screen.blit(pred_surface, (x, 70)) 

    chart_text = "Distribution:"
    chart_text_surface = label_font.render(chart_text, True, GREEN)
    screen.blit(chart_text_surface, (x +2, 110))

    chart_top = 150
    chart_height = 220
    chart_bottom = chart_top + chart_height
    num_bars = 10
    num_gap = 6
    bar_width = int((content_width - num_gap * (num_bars - 1)) / num_bars)

    pygame.draw.line(screen, GREEN, (x, chart_bottom), (x + content_width, chart_bottom), 2)

    values = distribution if distribution is not None else [0] * 10
    for idx, value in enumerate(values):
        bar_height = int(value * chart_height)
        bar_x = int(x + idx * (bar_width + num_gap))
        bar_y = chart_bottom - bar_height
        color = RED if predicted_digit == idx else GREY
        pygame.draw.rect(screen, color, (bar_x, bar_y, bar_width, bar_height))
        label_surface = label_font.render(str(idx), True, GREEN)
        label_rect = label_surface.get_rect(center=(bar_x + bar_width / 2, chart_bottom + 14))
        screen.blit(label_surface, label_rect)

def paint(board, brush_size=2):
    pos = pygame.mouse.get_pos()
    if pos[0] >= BOARD_SIZE:
        return
    grid_x = int(pos[0] / (BOARD_SIZE / board.length))
    grid_y = int(pos[1] / (BOARD_SIZE / board.length))
    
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
    global screen, clock, title_font, pred_font, label_font, predicted_digit, prediction_distribution

    pygame.init()
    screen = pygame.display.set_mode((WINDOW_WIDTH, WINDOW_HEIGHT))
    clock = pygame.time.Clock()
    screen.fill(WHITE)

    pressed = True
    pressed_timer = 0

    # Fonts
    title_font = pygame.font.SysFont('lucidaconsole', 33)
    pred_font = pygame.font.SysFont(None, 28)
    label_font = pygame.font.SysFont('lucidaconsole', 19) 

    predicted_digit = None
    prediction_distribution = None

    game_board = Board((56, 56))
        
    while True:
        mouse_x, mouse_y = pygame.mouse.get_pos()
        # Draw UI
        draw_blocks(game_board)
        draw_grid(game_board)
        draw_sidebar(predicted_digit, prediction_distribution)

        # Button implementation
        clear_btn = pygame.Rect(640, 420, 140, 40)
        pygame.draw.rect(screen, RED, clear_btn)
        clear_text = label_font.render("CLEAR CANVAS", True, YELLOW if clear_btn.collidepoint(mouse_x, mouse_y) else BLACK)
        screen.blit(clear_text, (clear_btn.x+5, clear_btn.y+10))

        view_btn = pygame.Rect(640, 480, 140, 40)
        pygame.draw.rect(screen, GREEN, view_btn)
        view_text = label_font.render("INPUT VIEW", True, YELLOW if view_btn.collidepoint(mouse_x, mouse_y) else BLACK)
        screen.blit(view_text, (view_btn.x+15, view_btn.y+10))

        # Events
        events = pygame.event.get()
        for event in events:
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            elif event.type == pygame.MOUSEBUTTONDOWN:
                if clear_btn.collidepoint(mouse_x, mouse_y):
                    game_board.reset_board()
                    predicted_digit = None
                    prediction_distribution = None
                elif view_btn.collidepoint(mouse_x, mouse_y):
                    show_image(guess_num(game_board)[0])
                else:
                    paint(game_board)

            elif event.type == pygame.MOUSEMOTION:
                if pygame.mouse.get_pressed()[0]:
                    paint(game_board)
                    pressed = True
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_RETURN:
                    _, predicted_digit, prediction_distribution = guess_num(game_board)
                elif event.key == pygame.K_RSHIFT:
                    show_image(guess_num(game_board)[0])
                elif event.key == pygame.K_BACKSPACE:
                    game_board.reset_board()
                    predicted_digit = None
                    prediction_distribution = None

        # Press checking to automatically detect the number
        if pressed:
            pressed_timer += 1
            if pressed_timer > 50:
                _, predicted_digit, prediction_distribution = guess_num(game_board)
                pressed_timer = 0
            pressed = False

        pygame.display.update()


'''AI IMPLEMENTATION'''

if len(sys.argv) != 3:
    raise ValueError("Usage: 'program file' 'model' 'mode' (import or save)") #Modes are import or save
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
        tf.keras.layers.Input(shape=(28, 28, 1)),

        # Data augmentation so the model generalises to freehand mouse strokes
        tf.keras.layers.RandomRotation(0.08),
        tf.keras.layers.RandomTranslation(0.1, 0.1),
        tf.keras.layers.RandomZoom(0.1),

        # First convolutional block
        tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(32, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(2,2)),
        tf.keras.layers.Dropout(0.25),

        # Second convolutional block
        tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Conv2D(64, (3, 3), padding="same", activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
        tf.keras.layers.Dropout(0.25),

        # Flatten units
        tf.keras.layers.Flatten(),

        # Hidden layer with dropout
        tf.keras.layers.Dense(256, activation="relu"),
        tf.keras.layers.Dropout(0.5),

        # Output layer
        tf.keras.layers.Dense(10, activation="softmax")
    ])

    # Train neural network
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

    early_stopping = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True
    )

    model.fit(
        x_train, y_train,
        epochs=30,
        validation_split=0.1,
        callbacks=[early_stopping]
    )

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
    global predicetd_digit, prediction_distribution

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
    predicted_digit = np.argmax(predictions)
    prediction_distribution = predictions[0]

    '''print(f"Prediction distribution: {prediction_distribution}")
    print(f"Predicted number: {predicted_digit}")'''


    return new_img, predicted_digit, prediction_distribution

# Utility message
print(f"Mnist digit guesser:\nUsage:\nMouse 1 to draw\n\
ENTER to predict number\nBACKSPACE to errase\n\
RIGHT SHIFT to predict with mnist image")

display()

# Program by Pedro Oubiña S. 2026