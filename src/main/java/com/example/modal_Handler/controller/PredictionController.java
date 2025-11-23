package com.example.modal_Handler.controller;

import ai.onnxruntime.OnnxTensor;
import ai.onnxruntime.OnnxValue;
import ai.onnxruntime.OrtEnvironment;
import ai.onnxruntime.OrtSession;
import jakarta.annotation.PostConstruct;
import org.springframework.http.ResponseEntity;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RequestParam;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.multipart.MultipartFile;

import java.io.InputStream;
import java.nio.FloatBuffer;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.util.Collections;
import java.util.HashMap;
import java.util.Map;

@RestController
@RequestMapping("/api")
public class PredictionController {

    private OrtEnvironment env;
    private OrtSession session;

    @PostConstruct
    public void init() throws Exception {
        env = OrtEnvironment.getEnvironment();
        InputStream modelStream = getClass().getResourceAsStream("/cat_classifier.onnx");
        if (modelStream == null) throw new RuntimeException("ONNX model not found!");

        Path tempFile = Files.createTempFile("model", ".onnx");
        Files.copy(modelStream, tempFile, StandardCopyOption.REPLACE_EXISTING);
        session = env.createSession(tempFile.toAbsolutePath().toString());
        System.out.println("ONNX Model Loaded");
    }

    @PostMapping("/predict")
    public ResponseEntity<?> predict(@RequestParam("file") MultipartFile file) throws Exception {
        if (file.isEmpty())
            return ResponseEntity.badRequest().body("No file uploaded");

        // Save the uploaded file temporarily
        Path tempFile = Files.createTempFile("upload-", file.getOriginalFilename());
        Files.copy(file.getInputStream(), tempFile, StandardCopyOption.REPLACE_EXISTING);
        byte[] imageBytes = Files.readAllBytes(tempFile);

        // Preprocess the image (resize, normalize)
        float[] inputData = ImagePreprocessor.prepareImage(imageBytes, 224, 224);

        // Create input tensor
        OnnxTensor inputTensor = OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), new long[]{1, 224, 224, 3});

        // Get input name dynamically
        String inputName = session.getInputNames().iterator().next();

        // Run inference
        try (OrtSession.Result result = session.run(Collections.singletonMap(inputName, inputTensor))) {

            // Get the first output tensor
            OnnxTensor outputTensor = (OnnxTensor) result.get(0);

            // Get the prediction value (probability for class "Dog")
            long[] shape = outputTensor.getInfo().getShape(); // e.g., [1, 1]
            float[] predictionArray = new float[(int) shape[1]];
            outputTensor.getFloatBuffer().get(predictionArray);

            float confidence;
            String label;

            if (predictionArray[0] > 0.5) {
                label = "Dog";
                confidence = predictionArray[0]; // probability for Dog
            } else {
                label = "Cat";
                confidence = 1 - predictionArray[0]; // probability for Cat
            }

            // Cleanup
            inputTensor.close();
            outputTensor.close();
            Files.delete(tempFile);

            // Prepare response
            Map<String, Object> response = new HashMap<>();
            response.put("prediction", label);
            response.put("confidence", confidence); // value between 0 and 1

            return ResponseEntity.ok(response);
        }
    }
}




