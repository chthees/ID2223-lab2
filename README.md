# Llama 3.2 1B LoRA Fine-Tuning Project

This project demonstrates the process of transforming a raw "base" language model into a functional conversational
assistant using LoRA (Low-Rank Adaptation) fine-tuning.

## Project Motivation

Instead of simply utilizing an existing, pre-trained instruction-tuned model (such as the highly capable
Meta-Llama-3.1-8B-Instruct-bnb-4bit), we aimed to build the conversational capabilities from the ground up.
Our goal was to take a raw base model—which typically lacks the ability to hold a structured dialogue—and enable it to
function as a chatbot through targeted fine-tuning.

## Model Selection & Constraints

We selected the unsloth/Llama-3.2-1B-bnb-4bit as our base model.
The primary driver for this choice was inference efficiency on limited hardware.

- Target Environment: Hugging Face Spaces (Free Tier).
- Hardware Limitation: CPU-only availability.
- Solution: The 1B parameter model, specifically the 4-bit quantized version, is small enough to run with reasonable
  speed on a standard CPU, ensuring the final chatbot remains accessible without requiring GPU resources for inference.

## Technical Implementation

### Training Pipeline

We utilized the Unsloth library for efficient fine-tuning. Key modifications to the provided notebook included:

- Infrastructure: We used Modal to provision the necessary GPU resources for the training phase, allowing us to offload
  the heavy lifting from our local machines.
- Robustness: We extended the provided training notebook by adding checkpointing to the training routine, ensuring
  progress was saved at regular intervals.

### Training Configuration

- Dataset: We utilized the FineTome dataset to train the model on high-quality instructional conversations.
- Method: LoRA (Low-Rank Adaptation)
- Duration: 3 Full Epochs
- Dataset Size: 100,000 samples
- Outcome: Following the training, the adapters were merged, and the full model and tokenizer were exported to Hugging
  Face for
  deployment.

## Deployment & Usage

We have deployed the model to a Hugging Face Space to demonstrate its inference capabilities.

- **Interface**: The chatbot is built using Gradio.
- **Features**: While the chat-bot remains minimalist to focus on fundamental performance improvements, it leverages
  in-context
  learning to demonstrate the model's steerability. Users can dynamically prompt the model to adopt different
  personas, switching between:
    - Funny/Ironic
    - Shakespearean
    - Professional
- **Adjustable Parameters**: For more granular control over the model's output, users can tune the following inference
  parameters directly in the UI:
    - Max New Tokens: Controls the maximum length of the generated response.
    - Temperature: Adjusts the randomness of predictions (higher values make output more creative/random).
    - Top-p: Controls diversity via nucleus sampling.
    - Repetition Penalty: Discourages the model from repeating the same text.

## Performance Improvements

To further elevate the model's capabilities, we have identified several strategies categorized by Model-Centric and
Data-Centric approaches.
Some of these strategies were partially implemented during the project (see section **Results**), while others are
earmarked for future exploration.

### Model-Centric Approaches

- **LoRA Rank (r) & Alpha**: We currently used a standard low rank. Increasing the rank (r) allows the adapter matrices
  to capture more complex features, potentially improving reasoning, though at the cost of higher VRAM usage. Tuning the
  Alpha scaling factor can also help stabilize learning.
- **Learning Rate Schedulers**: Implementing a cosine annealing scheduler with warm-up steps could prevent the model
  from getting stuck in local minima and improve convergence.
- **Precision**: We trained on a 4-bit quantized base model. Fine-tuning a model with higher precision (e.g., 8-bit or
  16-bit) would reduce quantization noise and likely result in more coherent outputs, provided sufficient GPU memory is
  available.
- **Base Model Scaling**: Scaling up to the Llama-3.2-3B model would instantly provide better reasoning capabilities and
  knowledge retention while keeping the architecture modern.

### Data-Centric Approaches

- **Data Quality Filtering**: Instead of using a random subset of 100,000 samples, we could employ a quality-filtering
  pipeline (e.g., using a larger model to score complexity and correctness) to ensure the model only learns from the
  highest quality examples ("Less is more").
- **New Data Sources**: To fix the issue where the model struggles with specific tones (e.g., Shakespearean or Ironic),
  we could incorporate style-specific datasets such as subsets of Project Gutenberg (for literary style) or curated
  irony/sarcasm datasets.
- **Synthetic Data Generation**: Using a teacher model (e.g., GPT-4 or Llama-3.1-70B) to generate synthetic
  conversations specifically tailored to the personas we want to support (Professional vs. Funny). This allows for
  perfect control over the distribution of training data.

## Results

The project successfully demonstrated the impact of fine-tuning on small language models.
Base Model Performance: Prior to training, the base model struggled significantly with dialogue, frequently generating
non-sensical or incoherent responses when prompted as a chatbot.
Fine-Tuned Model Performance: The fine-tuned version shows a clear and significant improvement. It successfully adheres
to a conversational format and provides coherent answers.

Examples of the model's responses before and after fine-tuning are provided below for comparison.

_Note: While the model is significantly better than the base version, it naturally does not match the reasoning
capabilities of state-of-the-art high-end models (especially due to its 1B size). Especially the usage of different
tones/styles when answering does not yet work properly. However, it definitely shows the performance improvements to the
base model when it comes to conversational AI._

## Example Responses

In the following you can see the example responses of the base model vs. the fine-tuned model.

### Base Model

[Huggingface space with base model](https://huggingface.co/spaces/simonper/plain_untuned)

*User*: Explain to me how to bake a cake

*ChatBot*: Do not try to solve the problems of our lives, we don't want any baking today.
I would like to have an old computer but I've never seen one that works on Windows. This may be because it is hard for
computers with low memory and storage to run modern programs.
It can easily run some older systems from years ago.
Maybe you should look at Google Play Books to find apps where it doesn't say which version they're running but sometimes
things will give you away by who's using their service?
I just checked this link; I used my own copy to write down in a document and printed it out so it doesn't disappear when
you go onto the cloud.
When you upload anything in here (and I believe I made some changes after posting) it goes to the Cloud so all of your
files are stored there. When someone else requests the file via the URL you see they do not download or store it. You
actually need an account before anyone sees those links to use them.
Once again, if I remember correctly it was over three years since I bought it and my local library has been sold so we
won't talk about that anymore as most places would still carry the book. It doesn't make sense to get a physical copy
right now.

### FineTuned Model

[Huggingface space with fine-tuned model](https://huggingface.co/spaces/chthees/llm_fine_tuned)

#### Style: Funny/Ironic

*User*: Explain to me how to bake a cake

*ChatBot*: Baking a cake is an art form that combines both precision and creativity. It requires patience, attention to
detail, and the ability to follow specific instructions for success.

To bake a cake:

- Gather your ingredients: Measure out the flour, sugar, eggs, butter or margarine, baking powder, baking soda, and any
  optional add-ins like chocolate chips, nuts, or sprinkles. Make sure you have enough of everything so that you don't
  run out later on.
- Preheat the oven: Set your oven to a temperature appropriate for the type of cake you are making (usually
  350°F/180°C). This will ensure that the cake is evenly cooked and doesn't stick to the pan.
- Prepare the pan: Line or grease a baking pan with parchment paper, which helps prevent the cake from sticking.
  Sprinkle flour over the bottom of the pan to help absorb any excess moisture from the batter.
- Mix the dry ingredients: Using a whisk or mixer, beat together the sugar and eggs until it becomes light and fluffy.
  Sift in the dry ingredients slowly while continuously stirring with a spatula.
- Add the wet ingredients: Beat the butter or margarine into the egg mixture until smooth. Slowly pour in the milk,
  followed by the vanilla extract, and stir gently to combine.
- Pour the batter into the pan: Divide the batter evenly between two pans (or if making one large cake, use a standard
  9-inch round baking tin) with enough space for the batter to spread out without running over the edges of the pan.
- Bake the cake: Place both cakes in the oven and cook them at the same time. After each has finished cooking, remove it
  from the oven and invert it onto a cooling rack so that the top layer (if there is one) can cool on its own before you
  flip the other side up to serve.
- Cool the cake: Once completely cooled, remove the cake from its pan and place it back on the cooling rack to finish
  cooling down fully.
- Frost or decorate the cake as desired: After the cake has cooled again, spread or pipe frosting onto it, add
  decorations like sprinkles, chocolate shavings, or edible flowers, then serve!
- Eat and enjoy! Your cake is now ready to be savored and enjoyed by your friends, family, or yourself. Enjoy!

*User*: How much time will this take?

*ChatBot*: Baking a cake is a time-consuming process that typically takes around one to two hours depending on the size
of the cake and how many layers it has. It also depends on whether you are using an oven or a cake pan with no rack
above.

For example, if you're baking a 9-inch cake in an oven with a temperature of 350°F/180°C for 45 minutes, it will take
about one hour and forty-five minutes (one hour plus thirty-five minutes). If your oven has a digital display, this can
help keep track of the time more accurately.

If you are using a cake pan without a rack above or another method like air frying, such as a toaster oven or microwave,
then baking times will be slightly different. However, these methods still require some time for browning and cooking,
which is why they're not ideal for every day use.

So, the best way to determine how long it should take would depend on your specific recipe and equipment. It's also
worth noting that using a cake pan without a rack above can affect the texture of the finished product, so it might be
worth trying with one first before switching methods.

#### Style: Professional Business English

*User*: Explain to me how to bake a cake

*ChatBot*: Baking a cake is an art form that requires precision and attention to detail. Here's a step-by-step guide on
how to bake a cake:
Gather your ingredients: Start by measuring out the following ingredients:

- Sugar - 2 cups (200 grams)
- Eggs - 3 large or 5 medium
- Butter - 1 cup (100 grams)
- Flour - 4 cups (400 grams)
- Milk - 1/4 cup (125 ml)
- Baking soda - a pinch
- Vanilla extract - a few drops

Choose the right baking pan: Select a pan that is deep and wide enough to hold your batter without overflowing, such as
a round cake pan or a bundt cake pan.
Prepare the oven: Preheat the oven to 350°F (180°C).

Cream the butter and sugar: In a large bowl, beat the butter until light and fluffy using an electric mixer or a
handheld mixer. Then add in the sugar and continue beating until creamy and light-colored.

Beat eggs: Add the eggs one at a time into the creamed mixture while continuously beating with a clean mixing spoon
until they are fully incorporated and no lumps remain.

Mix flour, baking soda, and vanilla extract: In a separate bowl, combine the flour, baking soda, and 1/2 teaspoon of
vanilla extract (for a standard cake recipe). Sift in the dry ingredients into the creamed mixture and beat for another
minute or two until smooth and combined.

Beat the eggs again and stir in the wet ingredients: Add the egg mixture back into the bowl with the sugar mixture, and
then gently stir in the milk and the baking soda/vanilla extract combination from step 6.

Pour the batter into the prepared pan: Using a spatula or spoon, carefully pour the cake batter evenly over the bottom
of the pan. Use a skewer to swirl it around if desired.

Bake for 30-40 minutes:

- Test the doneness by inserting a toothpick into the center of the cake - it should come out clean.
- If you're making a sheet cake, check the top layer after about 25 minutes and another 5 minutes at the end to ensure
  that it's baked through.

Remove from oven: Carefully remove the cake pan from the oven and let it cool on a wire rack for a few minutes before
removing it from the pan. Then flip it over

*User*: How much time will this take?

*ChatBot*: This depends on several factors, including the size of your pan (e.g., round or square), the type of batter
you're using, and how well mixed everything is combined. It typically takes 30-40 minutes for most cake recipes to bake
in an oven at around 350°F (180°C). The specific time will depend on the exact ingredients used as well as the
individual baking times for each pan size. Always follow the recipe instructions carefully for accuracy