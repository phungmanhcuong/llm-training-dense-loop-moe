# Lessons

What this study taught about training small models, in the order it hurt most.

1. **Lower the learning rate before blaming the model.** The biggest single gain came from
   cutting the learning rate to a fifth, not from more layers or experts. A run that stops
   improving is first an optimizer problem.

2. **Every claim needs a control that differs in one thing only.** Grow a model, and also
   restart the old one's optimizer; add experts, and also train the dense model the same way.
   Two early readings did not survive a closer look: "experts help" (the dense control
   matched them) and "32 layers add nothing" (it rested on L\* alone, which was equal at
   11,000 steps; the length-16 scores already showed a steady lead).

3. **One run of a recipe is not enough.** The same MoE recipe with 9 random seeds ended
   anywhere from never learning to solving chains of 12.

4. **The best score seen during training reads high.** It is the maximum of hundreds of
   noisy tests. Report the last score as well, or score the saved model again.

5. **Score saved models again with today's code.** Doing that here exposed a note that mixed
   a model's L\* from one step with its length-16 score from another.

6. **Check what a warning measures before trusting it.** The router warnings in the MoE logs
   fired on normal behaviour, so they cannot tell a broken router from a healthy one.

7. **Keep the raw logs and models somewhere permanent.** Two models and two full training
   histories were lost with a deleted cloud storage bucket; only their reports survive.
