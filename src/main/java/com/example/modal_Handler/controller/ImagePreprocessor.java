package com.example.modal_Handler.controller;

import javax.imageio.ImageIO;
import java.awt.*;
import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.IOException;

public class ImagePreprocessor {

    public static float[] prepareImage(byte[] imageBytes, int width, int height) throws IOException {
        BufferedImage img = ImageIO.read(new ByteArrayInputStream(imageBytes));
        BufferedImage resized = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);

        Graphics2D g = resized.createGraphics();
        g.drawImage(img, 0, 0, width, height, null);
        g.dispose();

        float[] result = new float[width * height * 3];
        int index = 0;
        for (int y = 0; y < height; y++) {
            for (int x = 0; x < width; x++) {
                int pixel = resized.getRGB(x, y);
                result[index++] = ((pixel >> 16) & 0xFF) / 255.0f; // R
                result[index++] = ((pixel >> 8) & 0xFF) / 255.0f;  // G
                result[index++] = (pixel & 0xFF) / 255.0f;         // B
            }
        }

        return result;
    }
}
