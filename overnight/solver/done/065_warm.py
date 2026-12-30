# idea 6: start from the rival's image, entering the schedule after the noisy part (t <= 60), so the noise cannot re-decide much
g = [('_ast1', [37, 49, 63, 67])]; m = json.loads((D/'m32_fullj_sc_f555w/meta.json').read_text()); f = np.load(MY/'rl_out/ast1_f555w.npy').astype(float)*m['normalization']['scale_a']
im = np.stack([f[i:i+128, j:j+128] for i, j in np.array(m['corners'])[g[0][1]]])[:, None]; im = im-np.median(im, (2, 3), keepdims=True)
sc = [s for s in schedule(25, rho_end=100, steps=4) if s[1] <= 60]; print(len(sc), 'iterations from t', sc[0][1])
job('warm_rival', g, 'f555w', sc, [1, 2], init={'_ast1': torch.from_numpy(np.concatenate([im]*2))})
