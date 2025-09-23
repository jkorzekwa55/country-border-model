# Country Border Prediction App

This React app lets users **draw a country border** on a canvas and then predicts which country it represents using a **TensorFlow.js model**.  
Users can also send feedback about the prediction to a **Supabase database**.

---

## Features

- 🎨 **Canvas drawing** – Draw a country border.  
- 🤖 **Prediction** – Click **Predict** to classify the drawing using a TensorFlow.js model.  
- 📝 **Feedback system** – Select the correct country (if prediction was wrong) and submit feedback. Feedback is saved in Supabase.  

---

## Project Structure
```plaintext
country-draw/
├── public/model                # Model files
├── src/                        # All project files
├────── utils/supabaseHelper   # Supabase helper
├────── App.tsx       
├── package.json
└── README.md                   
```
---

## Setup

### 1. Install dependencies

```bash
npm install
```

### 2. Configure Supabase

Create a file at `src/supabaseClient.ts` with the following content:

```ts
import { createClient } from "@supabase/supabase-js";

const supabaseUrl = "<YOUR_SUPABASE_URL>";
const supabaseAnonKey = "<YOUR_SUPABASE_ANON_KEY>";

export const supabase = createClient(supabaseUrl, supabaseAnonKey);
```

### 3. Run the app

```bash
npm run dev
```
The app will be available at http://localhost:5174.