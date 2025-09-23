import { supabase } from "../supabaseClient";

// Convert canvas dataURL to Blob
export function dataURLtoBlob(dataURL: string): Blob {
  const [_, base64] = dataURL.split(',');
  const binary = atob(base64);
  const array = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) {
    array[i] = binary.charCodeAt(i);
  }
  return new Blob([array], { type: 'image/png' });
}

export async function saveFeedback(dataURL: string, label: string, predictedCountries: string){
  const blob = dataURLtoBlob(dataURL);
  const fileName = `drawings/${label.replace(" ", "_")}_${Date.now()}.png`

  const { data: storageData, error: storageError } = await supabase.storage
    .from('user_drawings')
    .upload(fileName, blob);

  if (storageError) {
    console.log('Upload error', storageError);
  }

  const { data } = supabase.storage
    .from('user_drawings')
    .getPublicUrl(fileName);

  const { error } = await supabase
    .from('user_feedback')
    .insert([ {image_url: data.publicUrl, label, predicted_countries: predictedCountries}])

  if (error) console.error('DB insert error:', error);
  else console.log('Feedback saved successfully!');
}