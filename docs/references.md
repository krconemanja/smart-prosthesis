# References

Literature the project builds on.

## Semi-autonomous control

- Došen, S., Cipriani, C., Kostić, M., Controzzi, M., Carrozza, M. C., Popović, D. B. (2010). Cognitive vision system for control of dexterous prosthetic hands: Experimental evaluation. *Journal of NeuroEngineering and Rehabilitation*, 7:42. https://doi.org/10.1186/1743-0003-7-42
  Vision with rule-based reasoning mounted on the hand selects grasp type and size; the user triggers the grasp and controls hand orientation.

- Markovic, M., Dosen, S., Popovic, D., Graimann, B., Farina, D. (2015). Sensor fusion and computer vision for context-aware control of a multi degree-of-freedom prosthesis. *Journal of Neural Engineering*, 12(6):066022. https://doi.org/10.1088/1741-2560/12/6/066022
  Combines computer vision and inertial sensing with myoelectric activity for semi-autonomous, proportional control.

- Nobre Castro, M., Dosen, S. (2022). Semi-autonomous prosthesis control using minimal depth information and vibrotactile feedback. arXiv:2210.00541. https://arxiv.org/abs/2210.00541
  Argues that point-cloud processing is a barrier to embedded deployment and proposes reconstructing object shape from minimal depth data.

## Learned vision for grasp classification

- Ghazaei, G., Alameer, A., Degenaar, P., Morgan, G., Nazarpour, K. (2017). Deep learning-based artificial vision for grasp classification in myoelectric hands. *Journal of Neural Engineering*, 14(3):036025. https://doi.org/10.1088/1741-2552/aa6802
  CNN classifies objects into four grasp classes from images, without identifying the object or measuring its dimensions. Trained on ALOI plus the authors' own Newcastle Grasp Library.

## Multimodal fusion

- Wang, S., Zheng, J., Huang, Z., Zhang, X., Prado da Fonseca, V., Zheng, B., Jiang, X. (2022). Integrating computer vision to prosthetic hand control with sEMG: Preliminary results in grasp classification. *Frontiers in Robotics and AI*, 9:948238. https://doi.org/10.3389/frobt.2022.948238
  Fuses sEMG and vision for grasp classification.
