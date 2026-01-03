# AI_AD_GENERATOR
AdVision: AI-Powered Video Creation
AdVision is an AI-powered system that automatically transforms product images into professional video advertisements. It integrates computer vision, generative AI, and speech synthesis to create engaging promotional videos through an easy-to-use interface.

Overview
AdVision combines multiple advanced AI technologies to automate the end-to-end advertisement creation process. From object detection to background generation and voiceover synthesis, the system enables users—especially small businesses and creators—to generate marketing-ready video ads without technical expertise.

Key Features
Object Detection: Detects and isolates products using YOLOv8.
Background Generation: Creates themed backgrounds using Stable Diffusion.
Voiceover Generation: Produces natural-sounding speech using ElevenLabs TTS.
Video Assembly: Combines all components (image, background, and narration) into a cohesive video using MoviePy.
Frontend Interface: A simple Gradio application for non-technical users.

System Architecture
User Input: Upload product images and optional background prompts.
Object Detection: YOLOv8 identifies and crops the product.
Background Generation: Stable Diffusion generates the desired background.
Merging Module: Product is blended with the background using OpenCV.
Voiceover Generation: ElevenLabs API produces synchronized narration.
Video Rendering: MoviePy compiles visuals and audio into a final .mp4 video.

Requirements
Software
Python 3.8+
Libraries: ultralytics, diffusers, transformers, accelerate, moviepy, rembg, opencv-python, Pillow, numpy, requests
GPU with CUDA support (recommended)

Hardware
Minimum: 8 GB RAM, 4 GB VRAM GPU
Operating System: Windows, macOS, or Ubuntu

Results
Automated video generation in under 45 minutes per product.
Realistic product-background integration with synchronized, high-quality narration.
Tested successfully across categories such as toys, food items, and electronics.

Future Enhancements
Multilingual and expressive voice synthesis
Real-time video previews and advanced customization
Animated and 3D product visualizations
Cloud-based SaaS deployment for scalability
