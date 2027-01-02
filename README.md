
# How to run

```bash
    # activate the virtual environment
    source venv/bin/activate
    # change the active directory
    cd project
    # run the script 
    python3 face.py

```


# Face recognition with a compact Convolutional Neural Network on an embedded device
 Student: Beldi Darius Vlad <br>
 Country: China

## Problem Statement
Given 35 reference portraits of five personalities (7 each) and 10 other test portraits (2 each), the application returns, for every test image, the 3 closest reference images. Closeness is computed from face descriptions produced by a pre-trained CNN, and the target is an embedded device.

## Method

### Detection and alignament

I used *OpenCV YuNet* to find the faces, keep the biggest one, select the 5 landmarks (2 eyes, 1 nose point, 2 mouth corners) and align to 112 x 112 pixels.

### Description

 MobileFaceNet (w600k_mbf, InsightFace buffalo_sc), pre-trained on WebFace600K, gives an embedding that is then L2-normalised. No training was done.

### Matching
 Cosine distance `d = 1 − a · b` to all 35 references; the 3 smallest are returned.

### Software
 I used: Python, ONNX Runtime 1.32.0, OpenCV 4.14.0.

## Database 
I used photos of: 
- Xi Jingping
- Bruce Lee
- Fan Bingbing
- Jack Ma
- Jackie Chan

![dataset](./dataset.png)

1 row per person, 7 refrences, 2 tests

## Results

| Test image | 1st match (distance) | 2nd | 3rd |
| --- | --- | --- | --- |
| Bruce Lee 1 | images-3 (0.358) | images-6 (0.406) | images-2 (0.413) |
| Bruce Lee 2 | images-1 (0.663) | images-3 (0.723) | images (0.738) |
| Fan Bingbing 1 | images-4 (0.414) | images-2 (0.487) | images-3 (0.489) |
| Fan Bingbing 2 | images-2 (0.359) | images-5 (0.361) | images-3 (0.399) |
| Jack Ma 1 | images-1 (0.338) | images-4 (0.352) | images-5 (0.356) |
| Jack Ma 2 | images-5 (0.469) | images-1 (0.496) | images-4 (0.526) |
| Jackie Chan 1 | images-6 (0.303) | images (0.402) | images-4 (0.420) |
| Jackie Chan 2 | images-4 (0.272) | images-2 (0.289) | images-5 (0.294) |
| Xi Jinping 1 | 4 (0.206) | 5 (0.209) | 3 (0.211) |
| Xi Jinping 2 | 4 (0.188) | 1 (0.194) | 3 (0.222) |

![results](./results.png)


## Embedded execution

Because I didn't have access to a *Raspberry PI* I opted to simulate one using an Ubuntu 26.04.1 (arm based) VM with 3 GB of memory on a MacBook.
<br>
The complete details about the environment are : 

```bash 
 Static hostname: raspberryPi
       Icon name: computer-vm
         Chassis: vm 🖴
      Machine ID: e80dc18103993429803a34c0c3271c55
         Boot ID: 0d8e804e11be421595e0f41349b4d472
  Virtualization: qemu
Operating System: Ubuntu 26.04.1 LTS              
          Kernel: Linux 7.0.0-43-generic
    Architecture: arm64
 Hardware Vendor: QEMU
  Hardware Model: QEMU Virtual Machine
Hardware Version: virt-8.2
Firmware Version: edk2-stable202302-for-qemu
   Firmware Date: Wed 2023-03-01
    Firmware Age: 3y 10month  
  ```

The mean time per test image was 0.02s

## Conclusion

The compact network separated the five people on all 10 tests. The hardest case was the second Bruce Lee image, whose best distance (0.663) is much higher than the others, although the match is still correct. The Xi Jinping images gave the smallest distances (about 0.19 to 0.21), which suggests that they are very similar to their references.
