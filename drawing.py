import pygame
import sys
import random
import numpy as np
from PIL import Image
import pickle
from model import NeuralNetwork

pygame.init()

screen = pygame.display.set_mode((950, 700))
pygame.display.set_caption("Paint")

button_font = pygame.font.Font(None, 20)
label_font = pygame.font.Font(None, 22)
result_font = pygame.font.Font(None, 22)

draw_area = 28
scale = 20
draw_area_rect = pygame.Rect(300, 50, draw_area * scale, draw_area * scale)

start_button = pygame.Rect(50, 50, 200, 40)
label_pos = (50, 110)

change_button = pygame.Rect(50, 150, 200, 40)
save_button = pygame.Rect(50, 200, 200, 40)
clear_button = pygame.Rect(50, 250, 200, 40)

draw_surface = pygame.Surface((draw_area, draw_area))
draw_surface.fill((0, 0, 0))

words = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]
goal = ""
predict = ""


def draw_button(rect, text, mouse_pos):
    color = (0, 0, 0) if rect.collidepoint(mouse_pos) else (50, 50, 50)
    pygame.draw.rect(screen, color, rect)
    pygame.draw.rect(screen, (255, 255, 255), rect, 2)
    text_surf = button_font.render(text, True, (255, 255, 255))
    text_rect = text_surf.get_rect(center=rect.center)
    screen.blit(text_surf, text_rect)


def draw_label(text, pos):
    label_surf = label_font.render(text, True, (0, 0, 0))
    screen.blit(label_surf, pos)


def draw_result(message):
    result_surf = result_font.render(message, True, (0, 0, 0))
    screen.blit(result_surf, (50, 310))


def prepare_image(image_path):
    img = Image.open(image_path).convert('L')
    img_array = np.array(img) / 255.0
    img_flattened = img_array.flatten().reshape(1, -1)
    return img_flattened


def load_model(weights_path="model.pkl"):
    with open(weights_path, "rb") as file:
        w, b = pickle.load(file)
    neural_network = NeuralNetwork(inp=784, hid=[256, 128, 64], out=10, learn_rate=0.01)
    neural_network.w = w
    neural_network.b = b
    return neural_network


def prediction():
    img = prepare_image("paint.png")
    neural_network = load_model()
    predictions = neural_network.f_prop(img)
    predicted_class = np.argmax(predictions)
    return words[predicted_class]


def results():
    global predict
    pygame.image.save(draw_surface, "paint.png")
    try:
        predict = prediction()
    except Exception as e:
        predict = f"Error: {e}"


drawing = False
running = True
show_label = False
result = ""

while running:
    screen.fill((240, 240, 240))
    mouse_pos = pygame.mouse.get_pos()

    surface = pygame.transform.scale(draw_surface, (draw_area * scale, draw_area * scale))
    screen.blit(surface, draw_area_rect.topleft)
    pygame.draw.rect(screen, (0, 0, 0), draw_area_rect, 5)

    draw_button(start_button, "Start", mouse_pos)
    draw_button(change_button, "Change a Topic", mouse_pos)
    draw_button(save_button, "Save a Drawing", mouse_pos)
    draw_button(clear_button, "Clear an Area", mouse_pos)

    if show_label:
        draw_label(f"You need to draw: {goal}", label_pos)

    if result:
        draw_result(result)

    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if start_button.collidepoint(event.pos):
                goal = random.choice(words)
                show_label = True
                result = ""
            elif change_button.collidepoint(event.pos):
                goal = random.choice(words)
                result = ""
            elif save_button.collidepoint(event.pos):
                results()
                if predict == goal:
                    result = f"Correct, you drew {goal}"
                else:
                    result = f"Incorrect, you drew {predict}"
            elif clear_button.collidepoint(event.pos):
                draw_surface.fill((0, 0, 0))
                result = ""
            elif draw_area_rect.collidepoint(event.pos):
                drawing = True
        elif event.type == pygame.MOUSEBUTTONUP:
            drawing = False
        elif event.type == pygame.MOUSEMOTION:
            if drawing:
                x = (event.pos[0] - draw_area_rect.x)//scale
                y = (event.pos[1] - draw_area_rect.y)//scale
                if 0 <= x < draw_area and 0 <= y < draw_area:
                    pygame.draw.rect(draw_surface, (255, 255, 255), (x, y, 1, 1))

    pygame.display.flip()

pygame.quit()
sys.exit()
